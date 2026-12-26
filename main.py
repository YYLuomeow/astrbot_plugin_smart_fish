"""Smart reply plugin for AstrBot on OneBot v11 (aiocqhttp).

The plugin takes over group replies on the AstrBot LLM pipeline:

- only replies when a message is addressed to the bot (rule shortcut or judge model);
- debounces rapid messages and cancels stale generations;
- injects owner identity and recent group context as temporary content parts;
- answers pokes by poking back and replying with context.

Replies are produced by yielding ``event.request_llm(...)`` so they go through
the regular pipeline (``respond.stage: Prepare to send``).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import random
import re
import shutil
import time
import uuid
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from PIL import Image as PILImage

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import (
    At,
    File,
    Forward,
    Image,
    Json,
    Node,
    Nodes,
    Plain,
    Poke,
    Reply,
    Video,
)
from astrbot.api.platform import MessageType
from astrbot.api.provider import Provider, ProviderRequest
from astrbot.api.star import Context, Star, StarTools
from astrbot.api.web import json_response
from astrbot.api.web import request as web_request
from astrbot.core.agent.message import TextPart
from astrbot.core.utils.astrbot_path import get_astrbot_temp_path
from astrbot.core.utils.media_utils import (
    ImageInputTooLargeError,
    prepare_model_image,
)

from .proactive import ProactiveChatter, format_history_lines

PLUGIN_NAME = "astrbot_plugin_smart_fish"
MAX_DECISION_RECORDS = 100
# Image-to-text results are cached on disk, keyed by image content hash.
IMAGE_TEXT_CACHE_FILE = "image_text_cache.json"
# Bump this when the conversion prompt or image preprocessing changes, so stale
# results (for example first-frame-only captions of animated images) are ignored.
IMAGE_TEXT_CACHE_VERSION = "v10"
# Cache key prefix mapping a platform image URL to its converted description, so
# chat history can show what an image was about instead of a bare placeholder.
IMAGE_TEXT_URL_PREFIX = "url:"
DEFAULT_IMAGE_TEXT_CACHE_LIMIT = 200
# Fixed size of the per-session sliding window used for judging and injecting.
CONTEXT_MESSAGE_LIMIT = 100
# Number of recent chat lines injected as temporary context for a reply.
CONTEXT_INJECT_LIMIT = 30
VIDEO_SUFFIXES = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".flv",
    ".m4v",
    ".3gp",
    ".wmv",
}
# Merged forward messages are expanded into compact text for the model.
MAX_FORWARD_NODES = 30
MAX_FORWARD_CHARS = 1500
MAX_FORWARD_NODE_CHARS = 300
MAX_FORWARD_DEPTH = 2
MAX_FORWARD_IMAGES = 6
MAX_FORWARD_IMAGE_BYTES = 20 * 1024 * 1024

DEFAULT_JUDGE_PROMPT = (
    "下面是一段 QQ 群聊记录：\n"
    "{context}\n\n"
    "现在用户发送了：\n{message}\n\n"
    "请判断这条消息（或图片）是否在对你（群里的机器人，昵称小鲸鱼、大肥鱼）说话，"
    "或者是否在讨论需要你回应的内容。只回复一个 0 到 1 之间的数字，表示这条消息在对你说话的概率。"
)

DEFAULT_IMAGE_TO_TEXT_PROMPT = (
    "请把这张图片里的文字完整转写出来；如果没有文字，简要描述图片内容。"
    "只输出结果，不要额外说明。"
)

# Longest-edge cap used when preparing images for the caption model.
IMAGE_MODEL_MAX_SIZE = 1200
# Defaults mirror _conf_schema.json so a missing config key behaves the same.
DEFAULT_MONTAGE_MAX_SIZE = 1200
DEFAULT_MONTAGE_GRID = 4
# An animated image becomes a frame montage built from a frame sample: at most
# half of the frames are kept so cells stay readable. The grid size comes from
# the plugin config (N means at most N x N cells).
ANIMATION_MONTAGE_MAX_GRID = 10
ANIMATION_NOTICE = (
    "\n<system_notice>\n"
    "这是一张按阅读顺序（从左到右、从上到下）排列的 GIF 动画帧拼图。"
    "请把它当作一段连续动画，按顺序理解画面变化、角色动作和剧情发展；"
    "末尾空白格忽略，不要提到拼图、网格或抽帧。\n"
    "</system_notice>"
)

DECISION_PLATFORMS: dict[str, dict[str, str]] = {
    "tokenrhythm": {
        "base": "https://tokenrhythm.studio/v1",
        "model": "NeoHorse-Jev-4B",
        "path": "/decision",
    },
    "typesafe": {
        "base": "https://api.typesafe.ai/v1",
        "model": "jev-latest",
        "path": "/systemone",
    },
    "google": {
        "base": "https://generativelanguage.googleapis.com/v1beta/decisions",
        "model": "gemini-decision-2",
        "path": "/decisions",
    },
}

DEFAULT_DECISION_QUESTION = (
    "这条消息（或图片）是否在对群里的机器人说话，或者是否在讨论需要机器人回应的内容？"
)


def _gif_frame_delays(raw: bytes) -> list[int] | None:
    """Read per-frame playback delays straight from GIF block headers.

    Pillow's ``seek()`` decodes every frame, so collecting delays through it
    costs one full decode pass. Walking the block structure only skips the
    compressed data, which is nearly free even on weak CPUs.

    Args:
        raw: Complete GIF file content.

    Returns:
        Delays in milliseconds, one per image block, with missing or zero
        delays normalized to 100ms like viewers do. ``None`` when the content
        is not a GIF or the block structure is not recognized.
    """
    if raw[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    try:
        position = 6
        screen_flags = raw[position + 4]
        position += 7
        if screen_flags & 0x80:
            # Global color table: 3 bytes per entry, 2^(n+1) entries.
            position += 3 << ((screen_flags & 0x07) + 1)
        delays: list[int] = []
        pending = 100
        while position < len(raw):
            block = raw[position]
            position += 1
            if block == 0x3B:  # trailer
                break
            if block == 0x21:  # extension block
                label = raw[position]
                position += 1
                if label == 0xF9:  # graphic control extension
                    size = raw[position]
                    if size >= 4:
                        delay = raw[position + 2] | (raw[position + 3] << 8)
                        pending = delay * 10 if delay > 0 else 100
                    position += 1 + size
                while raw[position]:  # sub-block chain
                    position += 1 + raw[position]
                position += 1
            elif block == 0x2C:  # image descriptor
                local_flags = raw[position + 8]
                position += 9
                if local_flags & 0x80:
                    position += 3 << ((local_flags & 0x07) + 1)
                position += 1  # LZW minimum code size
                while raw[position]:
                    position += 1 + raw[position]
                position += 1
                delays.append(pending)
                pending = 100
            else:
                return None
    except IndexError:
        return None
    return delays or None


def _build_animation_montage(
    path: str,
    max_size: int,
    max_grid: int = ANIMATION_MONTAGE_MAX_GRID,
) -> tuple[str, bool] | None:
    """Tile sampled animation frames into one preview image.

    Adjacent GIF frames are usually near duplicates, so at most half of them are
    sampled: the storyline stays intact while each cell keeps more pixels. The
    grid grows with that sample count and stops at the grid capacity, and
    sampled frames are picked by playback time instead of frame index so slow,
    repetitive stretches do not eat most of the slots.

    Args:
        path: Local path of the source image.
        max_size: Longest-edge cap of the montage, without upscaling.
        max_grid: Grid capacity per side; ``3`` means at most ``3 x 3`` cells.

    Returns:
        ``(montage_path, True)`` for animations, or ``None`` for still images.
    """
    with PILImage.open(path) as image:
        total = getattr(image, "n_frames", 1)
        if total <= 1:
            return None
        image.seek(0)
        width, height = image.size
        # Keep at least two frames so very short animations still show motion.
        count = min(total, max(2, (total + 1) // 2), max_grid * max_grid)
        cols = math.isqrt(count - 1) + 1
        rows = (count + cols - 1) // cols
        if count == total:
            frame_indices = list(range(total))
        else:
            # Only skipped frames need playback times, so delays are read here
            # to skip a full decode pass for the common case.
            durations: list[int] | None = None
            try:
                durations = _gif_frame_delays(Path(path).read_bytes())
            except OSError as exc:
                logger.warning(f"[smart_fish] montage delay scan failed: {exc}")
            if durations is None or len(durations) != total:
                # Other animated formats still need Pillow, which decodes frames.
                durations = []
                for position in range(total):
                    image.seek(position)
                    duration = int(image.info.get("duration") or 0)
                    # Viewers fall back to 100ms when a frame has no duration.
                    durations.append(duration if duration > 0 else 100)
            total_ms = sum(durations)
            frame_indices = []
            for step in range(count):
                target = 0 if count == 1 else round(step * (total_ms - 1) / (count - 1))
                elapsed = 0
                chosen = total - 1
                for position, duration in enumerate(durations):
                    if target < elapsed + duration:
                        chosen = position
                        break
                    elapsed += duration
                frame_indices.append(chosen)

        # Each cell keeps at least max_size / max_grid on its longer side,
        # and small source frames are never upscaled.
        longest = max(width, height)
        cell_long = min(longest, max(1, max_size // max(cols, rows)))
        scale = cell_long / longest
        cell = (max(1, int(width * scale)), max(1, int(height * scale)))
        canvas = PILImage.new("RGB", (cell[0] * cols, cell[1] * rows), (255, 255, 255))
        try:
            for out_index, frame_index in enumerate(frame_indices):
                image.seek(frame_index)
                with image.convert("RGBA") as frame:
                    resized = frame
                    try:
                        if frame.size != cell:
                            resized = frame.resize(cell, PILImage.Resampling.LANCZOS)
                        canvas.paste(
                            resized,
                            (
                                (out_index % cols) * cell[0],
                                (out_index // cols) * cell[1],
                            ),
                            resized,
                        )
                    finally:
                        if resized is not frame:
                            resized.close()
            output_path = (
                Path(get_astrbot_temp_path())
                / f"smart_fish_montage_{time.time_ns()}.jpg"
            )
            canvas.save(output_path, format="JPEG", quality=88)
            montage_size = canvas.size
        finally:
            canvas.close()
    logger.info(
        f"[smart_fish] animation montage frames={count}/{total} grid={cols}x{rows} "
        f"size={montage_size[0]}x{montage_size[1]}"
    )
    return str(output_path), True


def _parse_blocklist(
    entries: list[Any],
) -> tuple[set[str], set[str], set[tuple[str, str]]]:
    """Split blocklist entries into group, user and group-scoped user rules.

    Args:
        entries: Raw config lines. ``group:123456`` or ``123456`` blocks a
            group, ``qq:789`` blocks a user everywhere and ``123456:789``
            blocks one user in one group.

    Returns:
        Group ids, user ids and (group id, user id) pairs to suppress.
    """
    groups: set[str] = set()
    users: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    for entry in entries or []:
        text = str(entry).strip()
        if not text:
            continue
        lowered = text.lower()
        if lowered.startswith("group:"):
            group_id = text[6:].strip()
            if group_id:
                groups.add(group_id)
        elif lowered.startswith("qq:"):
            user_id = text[3:].strip()
            if user_id:
                users.add(user_id)
        elif ":" in text:
            group_id, _, user_id = text.partition(":")
            group_id, user_id = group_id.strip(), user_id.strip()
            if group_id and user_id:
                pairs.add((group_id, user_id))
        else:
            groups.add(text)
    return groups, users, pairs


class SmartReplyPlugin(Star):
    """Gate replies, debounce generations and teach the bot who its owner is."""

    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context, config)
        self.config: dict = config or {}
        # Migrate keys saved as comma-separated strings before the schema moved
        # to list fields, so the WebUI list editor receives a proper array.
        judge_config = self.config.get("judge")
        if isinstance(judge_config, dict):
            migrated = False
            for platform in DECISION_PLATFORMS:
                key_field = f"{platform}_api_key"
                raw_keys = judge_config.get(key_field)
                if isinstance(raw_keys, str):
                    judge_config[key_field] = [
                        key.strip() for key in raw_keys.split(",") if key.strip()
                    ]
                    migrated = True
            if migrated and hasattr(self.config, "save_config"):
                self.config.save_config()
        self._states: dict[str, dict[str, Any]] = {}
        self._decision_records: deque[dict[str, Any]] = deque(
            maxlen=MAX_DECISION_RECORDS
        )
        self._decision_seq = 0
        # Last key index that completed a request per decision platform; the
        # next request starts there and rotates on failure.
        self._decision_key_index: dict[str, int] = {}
        self._image_text_cache: dict[str, str] = {}
        # Pending image path -> platform URL, used to remember which history
        # message a converted description belongs to.
        self._image_url_by_path: dict[str, str] = {}
        self._cache_limit = DEFAULT_IMAGE_TEXT_CACHE_LIMIT
        self._cache_path: Path | None = None
        self._load_image_text_cache()
        self.context.register_web_api(
            f"/{PLUGIN_NAME}/decision/records",
            self.get_decision_records,
            ["GET"],
            "List recent reply judgement records",
        )
        self.context.register_web_api(
            f"/{PLUGIN_NAME}/decision/records/clear",
            self.clear_decision_records,
            ["POST"],
            "Clear reply judgement records",
        )
        self.context.register_web_api(
            f"/{PLUGIN_NAME}/decision/test",
            self.test_decision,
            ["POST"],
            "Test the configured JEV decision model",
        )
        self._proactive = ProactiveChatter(self, StarTools.get_data_dir(PLUGIN_NAME))
        self._repeat_states: dict[str, dict[str, Any]] = {}
        self._repeat_tasks: set[asyncio.Task[Any]] = set()
        self._friend_cache: dict[str, tuple[float, set[str]]] = {}

    async def initialize(self) -> None:
        """Start the proactive chat scheduler when the plugin is loaded."""
        self._proactive.start()

    async def terminate(self) -> None:
        """Stop the proactive scheduler before the plugin is unloaded."""
        await self._proactive.stop()
        for task in list(self._repeat_tasks):
            task.cancel()
        self._repeat_tasks.clear()
        self._repeat_states.clear()
        self._friend_cache.clear()

    def _record_judgement(self, record: dict[str, Any]) -> int:
        """Append one judgement record shown by the plugin view.

        Args:
            record: Judgement details including request, response and result.

        Returns:
            The id of the appended record, used to fill in the reply later.
        """
        self._decision_seq += 1
        record["id"] = self._decision_seq
        record["time"] = time.time()
        self._decision_records.append(record)
        return record["id"]

    async def get_decision_records(self):
        """Return recent judgement records and the active judge settings.

        Returns:
            A JSON response with newest records first.
        """
        limit = web_request.query.get("limit", 50, type=int)
        limit = min(max(limit, 1), MAX_DECISION_RECORDS)
        judge_config = self.config.get("judge") or {}
        mode = str(judge_config.get("mode") or "llm").strip().lower()
        platform = str(judge_config.get("platform") or "tokenrhythm").strip().lower()
        preset = DECISION_PLATFORMS.get(platform, DECISION_PLATFORMS["tokenrhythm"])
        try:
            threshold = float(judge_config.get("threshold", 0.5))
        except (TypeError, ValueError):
            threshold = 0.5
        settings = {
            "enabled": bool(judge_config.get("enabled", True)),
            "mode": mode,
            "platform": platform if mode == "decision" else "",
            "model": "",
            "threshold": threshold,
        }
        if mode == "decision":
            settings["model"] = (
                str(judge_config.get(f"{platform}_model_id") or "").strip()
                or preset["model"]
            )
        try:
            settings["context_count"] = int(self.config.get("judge_context_count", 10))
        except (TypeError, ValueError):
            settings["context_count"] = 10
        settings["image_to_text"] = bool(
            (self.config.get("image_to_text") or {}).get("enabled", True)
        )
        return json_response(
            {
                "settings": settings,
                "total": len(self._decision_records),
                "records": list(reversed(list(self._decision_records)))[:limit],
            }
        )

    async def clear_decision_records(self):
        """Drop all stored judgement records.

        Returns:
            A JSON response confirming the reset.
        """
        self._decision_records.clear()
        return json_response({"cleared": True})

    async def test_decision(self):
        """Run a one-off JEV decision request with the saved configuration.

        Returns:
            A JSON response describing whether the configured JEV platform is
            usable, including probability, attempt count, duration and error.
        """
        try:
            body = await web_request.json(default={})
        except Exception:  # noqa: BLE001 - malformed bodies fall back to defaults
            body = {}
        if not isinstance(body, dict):
            body = {}
        message = str(body.get("message") or "").strip() or "测试：今晚一起打游戏吗？"
        call = await self._request_decision(
            self.config.get("judge") or {}, "(none)", message
        )
        probability = call["probability"]
        threshold = call["threshold"]
        result = probability is not None and probability >= threshold
        logger.info(
            f"[smart_fish] decision test({call['platform']}) "
            f"{'OK' if probability is not None else 'FAIL'} "
            f"p={probability if probability is not None else 'unknown'} "
            f"{call['duration_ms']}ms"
            + (f" error={call['error']}" if call["error"] else "")
        )
        return json_response(
            {
                "ok": probability is not None,
                "result": result,
                "platform": call["platform"],
                "endpoint": call["endpoint"],
                "model": call["model"],
                "threshold": threshold,
                "probability": probability,
                "attempts": call["attempts"],
                "duration_ms": call["duration_ms"],
                "error": call["error"],
                "response": call["response"][:1000],
            }
        )

    def _load_image_text_cache(self) -> None:
        """Load the persisted image-to-text cache and apply cache settings.

        The ``cache_clear`` switch empties the cache once and is then saved back
        as disabled, so later reloads keep the cache.
        """
        config = self.config.get("image_to_text") or {}
        try:
            self._cache_path = (
                StarTools.get_data_dir(PLUGIN_NAME) / IMAGE_TEXT_CACHE_FILE
            )
        except (RuntimeError, ValueError) as exc:
            logger.warning(f"[smart_fish] image text cache disabled: {exc}")
            self._cache_path = None

        try:
            self._cache_limit = int(
                config.get("cache_size", DEFAULT_IMAGE_TEXT_CACHE_LIMIT)
            )
        except (TypeError, ValueError):
            self._cache_limit = DEFAULT_IMAGE_TEXT_CACHE_LIMIT
        self._cache_limit = max(self._cache_limit, 1)

        if config.get("cache_clear"):
            self._image_text_cache.clear()
            self._save_image_text_cache()
            config["cache_clear"] = False
            save_config = getattr(self.config, "save_config", None)
            if callable(save_config):
                save_config()
            logger.info("[smart_fish] image text cache cleared")
            return

        if not config.get("cache_enabled", True) or self._cache_path is None:
            return
        if not self._cache_path.exists():
            return
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(f"[smart_fish] failed to load image text cache: {exc}")
            return
        if not isinstance(data, dict):
            return
        self._image_text_cache = {
            str(key): str(value) for key, value in data.items() if value
        }
        while len(self._image_text_cache) > self._cache_limit:
            self._image_text_cache.pop(next(iter(self._image_text_cache)))

    def _save_image_text_cache(self) -> None:
        """Persist the image-to-text cache, logging instead of raising on errors."""
        if self._cache_path is None:
            return
        try:
            self._cache_path.write_text(
                json.dumps(self._image_text_cache, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning(f"[smart_fish] failed to save image text cache: {exc}")

    def _state(self, umo: str) -> dict[str, Any]:
        """Return the mutable per-session state, creating it on demand.

        Args:
            umo: Unified message origin of the session.

        Returns:
            The session state holding recent messages, pending messages and the
            sender whose reply is currently being generated.
        """
        state = self._states.get(umo)
        if state is None:
            recent_limit = CONTEXT_MESSAGE_LIMIT
            try:
                # Judged messages may need more history than the injected context.
                recent_limit = max(
                    recent_limit, int(self.config.get("judge_context_count", 10))
                )
            except (TypeError, ValueError):
                pass
            state = {
                "recent": deque(maxlen=max(recent_limit, 1)),
                "pending": {},
                "active_sender": "",
            }
            self._states[umo] = state
        return state

    @filter.platform_adapter_type(filter.PlatformAdapterType.AIOCQHTTP)
    @filter.event_message_type(filter.EventMessageType.ALL, priority=-100)
    async def on_message(self, event: AstrMessageEvent):
        """Dispatch poke notices and normal messages to the reply flow.

        Args:
            event: Incoming OneBot v11 message event.

        Yields:
            Provider requests that produce replies through the pipeline.
        """
        # Proactive wakeups are queued by this plugin itself and are not user input.
        if event.get_extra("smart_fish_proactive") or (
            getattr(event, "event_kind", "message") != "message"
        ):
            return
        # qq_enhance republishes platform notices as synthetic reply events. A
        # poke notice is answered by _handle_poke itself, so replying to the
        # copy as well makes both generations abort each other and neither is
        # ever sent.
        poke_config = self.config.get("poke") or {}
        if (
            poke_config.get("reply", True)
            and getattr(event, "notice_response", False)
            and getattr(event, "platform_event_type", None) == "notify/poke"
        ):
            event.should_call_llm(True)
            return
        if event.get_extra("handlers_parsed_params"):
            return
        # Some platforms report the bot's own outgoing messages. They are not
        # user activity: counting them would reset the unanswered cap, and
        # judging them would make the bot reply to itself.
        if str(event.get_sender_id()) == str(event.get_self_id()):
            return
        messages = event.get_messages()
        if await self._should_ignore_private_message(event, messages):
            event.should_call_llm(True)
            return
        # A message that mentions other people without mentioning the bot is
        # not addressed to the bot, even if it contains an alias in text.
        if not event.is_private_chat():
            at_targets = [str(comp.qq) for comp in messages if isinstance(comp, At)]
            if at_targets and str(event.get_self_id()) not in at_targets:
                logger.info(
                    f"[smart_fish] ignored message mentioning others "
                    f"sender={event.get_sender_id()} targets={','.join(at_targets)}"
                )
                event.should_call_llm(True)
                return
        # Real traffic resets the idle timer used by proactive chat.
        self._proactive.note_activity(event.unified_msg_origin)
        # This plugin owns the reply decision, so the default LLM call is blocked.
        event.should_call_llm(True)

        if any(isinstance(comp, Poke) for comp in messages):
            async for request in self._handle_poke(event, messages):
                yield request
            return
        self._maybe_schedule_repeat(event, messages)
        async for request in self._handle_message(event, messages):
            yield request

    @staticmethod
    def _raw_private_sub_type(event: AstrMessageEvent) -> str:
        """Read the OneBot private sub_type from the raw platform event."""
        raw = getattr(getattr(event, "message_obj", None), "raw_message", None)
        if isinstance(raw, dict):
            return str(raw.get("sub_type") or "")
        getter = getattr(raw, "get", None)
        if callable(getter):
            try:
                return str(getter("sub_type") or "")
            except Exception:  # noqa: BLE001 - raw event shape is optional
                return ""
        return ""

    async def _private_sender_is_friend(self, event: AstrMessageEvent) -> bool:
        """Check whether a private sender is in the bot's friend list."""
        sender_id = str(event.get_sender_id() or "")
        if not sender_id:
            return False
        bot = getattr(event, "bot", None)
        if bot is None:
            return False
        key = f"{event.get_platform_id()}:{event.get_self_id()}"
        now = time.time()
        cached = self._friend_cache.get(key)
        if cached is None or now - cached[0] >= 300:
            try:
                data = await bot.call_action("get_friend_list")
            except Exception as exc:  # noqa: BLE001 - fail closed for service messages
                logger.debug(f"[smart_fish] get_friend_list failed: {exc}")
                return False
            friends: set[str] = set()
            items = data
            if isinstance(data, dict):
                items = data.get("friends") or data.get("list") or []
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        uid = item.get("user_id") or item.get("uin")
                        if uid is not None:
                            friends.add(str(uid))
            self._friend_cache[key] = (now, friends)
            cached = (now, friends)
        return sender_id in cached[1]

    async def _should_ignore_private_message(
        self, event: AstrMessageEvent, messages: list
    ) -> bool:
        """Ignore private messages from official/service accounts and strangers.

        Official accounts, mail reminders, and system notifications arrive as
        private messages but cannot receive replies ("please add them as a
        friend first"). They usually carry no real nickname or use the QQ number
        as their name, so they are dropped before any reply pipeline work.
        Card-only messages from senders outside the friend list are ignored too.
        """
        if not event.is_private_chat():
            return False
        sender_id = str(event.get_sender_id() or "")
        sender_name = str(event.get_sender_name() or "").strip()
        sub_type = self._raw_private_sub_type(event)
        if not sender_name or sender_name == sender_id:
            logger.info(
                f"[smart_fish] ignored service private message sender={sender_id} "
                f"name={sender_name!r} sub_type={sub_type!r}"
            )
            return True
        has_card = False
        card_only = True
        for comp in messages:
            if isinstance(comp, Json):
                has_card = True
                continue
            if isinstance(comp, Plain):
                if str(comp.text or "").strip():
                    card_only = False
                    break
                continue
            card_only = False
            break
        if not has_card or not card_only:
            return False
        is_friend = await self._private_sender_is_friend(event)
        if is_friend or sub_type == "group":
            return False
        logger.info(
            f"[smart_fish] ignored private card sender={sender_id} "
            f"name={sender_name!r} sub_type={sub_type!r} friend={is_friend}"
        )
        return True

    @staticmethod
    def _format_json_card(data: Any) -> str:
        """Extract a short readable description from a QQ JSON card component."""
        if not isinstance(data, dict):
            return ""
        outer = data
        card = data
        nested = data.get("data")
        if isinstance(nested, str):
            try:
                parsed = json.loads(nested)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                card = parsed
        elif isinstance(nested, dict):
            card = nested
        sources: list[dict[str, Any]] = [outer]
        if card is not outer:
            sources.append(card)
        meta = card.get("meta") or outer.get("meta")
        if isinstance(meta, dict):
            sources.extend(value for value in meta.values() if isinstance(value, dict))
        fields: list[str] = []
        for source in sources:
            for key in ("prompt", "title", "desc", "summary", "description"):
                value = source.get(key)
                if not isinstance(value, str):
                    continue
                text = " ".join(value.split())
                if text and text not in fields:
                    fields.append(text)
            for key in ("qqdocurl", "jumpUrl", "url"):
                value = source.get(key)
                if (
                    isinstance(value, str)
                    and value.startswith("http")
                    and value not in fields
                ):
                    fields.append(value)
            if len(fields) >= 5:
                break
        if not fields:
            return ""
        text = " | ".join(field[:120] for field in fields[:5])
        return f"[卡片] {text[:300]}"

    @staticmethod
    def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
        """Parse an integer setting safely and clamp it to the allowed range."""
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = default
        return max(minimum, min(number, maximum))

    def _forward_config(self) -> dict[str, Any]:
        """Return normalized merged-forward limits from plugin settings."""
        raw = self.config.get("forward")
        if not isinstance(raw, dict):
            raw = {}
        return {
            "enabled": bool(raw.get("enabled", True)),
            "max_nodes": self._bounded_int(
                raw.get("max_nodes"), MAX_FORWARD_NODES, 1, 100
            ),
            "max_depth": self._bounded_int(
                raw.get("max_depth"), MAX_FORWARD_DEPTH, 0, 5
            ),
            "max_chars": self._bounded_int(
                raw.get("max_chars"), MAX_FORWARD_CHARS, 100, 10000
            ),
            "node_max_chars": self._bounded_int(
                raw.get("node_max_chars"), MAX_FORWARD_NODE_CHARS, 50, 2000
            ),
            "max_images": self._bounded_int(
                raw.get("max_images"), MAX_FORWARD_IMAGES, 0, 20
            ),
            "max_image_bytes": self._bounded_int(raw.get("max_image_mb"), 20, 1, 100)
            * 1024
            * 1024,
        }

    @staticmethod
    def _forward_payload_nodes(payload: Any) -> list[Any]:
        """Return the node list from common OneBot get_forward_msg responses."""
        if isinstance(payload, list):
            return payload
        if not isinstance(payload, dict):
            return []
        item_type = str(payload.get("type") or "").lower()
        data = payload.get("data")
        if item_type in {"node", "forward", "message"} and isinstance(data, dict):
            return [payload]
        for key in ("messages", "nodes"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        message = payload.get("message")
        if isinstance(message, list):
            return message
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return SmartReplyPlugin._forward_payload_nodes(data)
        if any(
            key in payload
            for key in (
                "sender",
                "nickname",
                "name",
                "user_id",
                "uin",
                "raw_message",
            )
        ) or isinstance(payload.get("content"), list):
            return [payload]
        return []

    @staticmethod
    def _forward_node_parts(item: Any) -> tuple[str, Any]:
        """Return ``(sender_label, content)`` for one forward node."""
        if not isinstance(item, dict):
            return "未知用户", item
        data = item.get("data")
        if str(item.get("type") or "").lower() in {
            "node",
            "forward",
            "message",
        } and isinstance(data, dict):
            source = data
        else:
            source = item
        sender = source.get("sender")
        if not isinstance(sender, dict):
            sender = {}
        name = (
            sender.get("card")
            or sender.get("nickname")
            or source.get("nickname")
            or source.get("name")
            or ""
        )
        uid = sender.get("user_id") or source.get("user_id") or source.get("uin") or ""
        content = source.get("content")
        if content is None:
            content = source.get("message")
        if content is None and "raw_message" in source:
            content = source.get("raw_message")
        return str(name or uid or "未知用户"), content

    @staticmethod
    def _format_forward_segment(seg: Any) -> tuple[str, list[str]]:
        """Convert one OneBot segment inside a forward node to short text."""
        if isinstance(seg, str):
            return seg, []
        if not isinstance(seg, dict):
            return "", []
        seg_type = str(seg.get("type") or "").lower()
        data = seg.get("data") if isinstance(seg.get("data"), dict) else {}
        if seg_type in {"text", "plain"}:
            return str(data.get("text") or seg.get("text") or ""), []
        if seg_type == "image":
            urls: list[str] = []
            for key in ("url", "file"):
                value = str(data.get(key) or "")
                if value.startswith(("http://", "https://")):
                    urls.append(value)
                    break
            return "[图片]", urls
        if seg_type in {"face", "mface"}:
            return "[表情]", []
        if seg_type == "at":
            name = data.get("name") or data.get("qq") or ""
            return f"@{name}", []
        if seg_type == "reply":
            return "[引用]", []
        if seg_type == "record":
            return "[语音]", []
        if seg_type == "video":
            return "[视频]", []
        if seg_type == "file":
            name = data.get("name") or data.get("file_name") or data.get("file") or ""
            return (f"[文件:{name}]" if name else "[文件]"), []
        if seg_type in {"json", "xml", "ark"}:
            return "[卡片]", []
        if seg_type in {"markdown", "markdown_plain"}:
            return str(data.get("markdown") or data.get("content") or ""), []
        if seg_type in {"forward", "node", "nodes"}:
            return "[嵌套转发]", []
        if seg_type in {"poke", "dice", "rps", "shake"}:
            return f"[{seg_type}]", []
        return "", []

    def _format_forward_components(
        self, comp: Any, limits: dict[str, Any] | None = None
    ) -> str:
        """Format pre-expanded AstrBot Node/Nodes components into text."""
        limits = limits or self._forward_config()
        nodes = comp.nodes if isinstance(comp, Nodes) else [comp]
        lines: list[str] = []
        for node in list(nodes)[: limits["max_nodes"]]:
            label = str(
                getattr(node, "name", "") or getattr(node, "uin", "") or "未知用户"
            )
            pieces: list[str] = []
            for sub in getattr(node, "content", []) or []:
                if isinstance(sub, Plain):
                    pieces.append(str(sub.text or ""))
                elif isinstance(sub, Image):
                    pieces.append("[图片]")
                elif isinstance(sub, At):
                    pieces.append(
                        f"@{getattr(sub, 'name', '') or getattr(sub, 'qq', '')}"
                    )
                elif isinstance(sub, File):
                    file_name = str(getattr(sub, "name", "") or "")
                    pieces.append(f"[文件:{file_name}]" if file_name else "[文件]")
                else:
                    seg_type = getattr(getattr(sub, "type", None), "value", None)
                    pieces.append(f"[{seg_type or '消息'}]")
            body = "".join(pieces).strip() or "[空消息]"
            lines.append(f"{label}: {body[: limits['node_max_chars']]}")
        if not lines:
            return "合并转发消息"
        text = "\n".join(lines)
        return f"合并转发消息：\n{text[: limits['max_chars']]}"

    def _raw_forward_id(self, event: AstrMessageEvent, comp: Any, index: int) -> str:
        """Read a forward id, falling back to the raw OneBot message segment."""
        value = getattr(comp, "id", None)
        if value not in (None, ""):
            return str(value)
        raw = getattr(getattr(event, "message_obj", None), "raw_message", None)
        if raw is None or not hasattr(raw, "get"):
            return ""
        segments = raw.get("message")
        if not isinstance(segments, list):
            return ""
        forward_segments = [
            item
            for item in segments
            if isinstance(item, dict) and item.get("type") == "forward"
        ]
        if index >= len(forward_segments):
            return ""
        data = forward_segments[index].get("data")
        if not isinstance(data, dict):
            return ""
        for key in ("id", "resid", "res_id", "forward_id"):
            candidate = data.get(key)
            if candidate not in (None, ""):
                return str(candidate)
        return ""

    async def _call_event_action(
        self, event: AstrMessageEvent, action: str, **params: Any
    ) -> Any:
        """Call one OneBot action through the event bot when available."""
        bot = getattr(event, "bot", None)
        if bot is None:
            return None
        call = getattr(bot, "call_action", None)
        if not callable(call):
            api = getattr(bot, "api", None)
            call = getattr(api, "call_action", None)
        if not callable(call):
            return None
        return await call(action, **params)

    async def _fetch_forward_payload(
        self, event: AstrMessageEvent, forward_id: str
    ) -> Any:
        """Fetch merged-forward content, accepting message_id or id parameter."""
        if not forward_id:
            return None
        last_error = ""
        for key in ("message_id", "id"):
            try:
                payload = await self._call_event_action(
                    event, "get_forward_msg", **{key: forward_id}
                )
            except Exception as exc:  # noqa: BLE001 - try the other param name
                last_error = str(exc)
                continue
            if payload:
                return payload
        if last_error:
            logger.warning(
                f"[smart_fish] get_forward_msg failed id={forward_id}: {last_error}"
            )
        return None

    async def _download_forward_image(
        self, url: str, max_bytes: int | None = None
    ) -> str:
        """Download one image nested in a forward message for captioning."""
        url = str(url or "").strip()
        if not url.startswith(("http://", "https://")):
            return ""
        byte_limit = max_bytes if max_bytes is not None else MAX_FORWARD_IMAGE_BYTES
        suffix = Path(urlsplit(url).path).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}:
            suffix = ".jpg"
        target = (
            Path(get_astrbot_temp_path())
            / f"smart_fish_forward_{uuid.uuid4().hex[:16]}{suffix}"
        )
        timeout = aiohttp.ClientTimeout(total=15)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url) as response:
                    if response.status != 200:
                        return ""
                    raw = await response.read()
            if not raw or len(raw) > byte_limit:
                return ""
            target.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(target.write_bytes, raw)
            return str(target)
        except Exception as exc:  # noqa: BLE001 - forward images are optional
            logger.debug(f"[smart_fish] forward image download failed: {exc}")
            return ""

    async def _render_forward_content(
        self,
        event: AstrMessageEvent,
        content: Any,
        image_urls: list[str],
        depth: int,
        limits: dict[str, Any],
    ) -> str:
        """Render one forward node's content (segments, text or nested forward)."""
        if isinstance(content, str):
            return content
        if isinstance(content, dict):
            content = [content]
        if not isinstance(content, list):
            return ""
        pieces: list[str] = []
        for seg in content:
            if isinstance(seg, str):
                pieces.append(seg)
                continue
            if not isinstance(seg, dict):
                continue
            seg_type = str(seg.get("type") or "").lower()
            data = seg.get("data") if isinstance(seg.get("data"), dict) else {}
            if seg_type in {"forward", "node", "nodes"} and depth < limits["max_depth"]:
                nested_payload: Any = None
                nested_id = str(
                    data.get("id") or data.get("resid") or data.get("res_id") or ""
                ).strip()
                if nested_id:
                    nested_payload = await self._fetch_forward_payload(event, nested_id)
                elif seg_type in {"node", "nodes"} and (
                    "nickname" in data or "name" in data or "uin" in data
                ):
                    nested_label, nested_content = self._forward_node_parts(seg)
                    nested_body = await self._render_forward_content(
                        event, nested_content, image_urls, depth + 1, limits
                    )
                    nested_body = " ".join(nested_body.split()).strip()
                    if len(nested_body) > limits["node_max_chars"]:
                        nested_body = nested_body[: limits["node_max_chars"]] + "…"
                    pieces.append(
                        f"[嵌套转发] {nested_label}: {nested_body or '[空消息]'}"
                    )
                    continue
                elif isinstance(data.get("content"), list):
                    nested_payload = {"messages": data.get("content")}
                elif seg_type in {"node", "nodes"}:
                    nested_payload = [seg]
                if nested_payload is not None:
                    nested = await self._render_forward_payload(
                        event,
                        nested_payload,
                        image_urls,
                        depth + 1,
                        limits,
                    )
                    if nested:
                        pieces.append(f"[嵌套转发]{nested}")
                        continue
                pieces.append("[嵌套转发]")
                continue
            text, urls = self._format_forward_segment(seg)
            if text:
                pieces.append(text)
            for url in urls:
                if len(image_urls) < limits["max_images"]:
                    image_urls.append(url)
        return "".join(pieces)

    async def _render_forward_payload(
        self,
        event: AstrMessageEvent,
        payload: Any,
        image_urls: list[str],
        depth: int = 0,
        limits: dict[str, Any] | None = None,
    ) -> str:
        """Render a get_forward_msg response into compact ``昵称: 内容`` lines."""
        limits = limits or self._forward_config()
        nodes = self._forward_payload_nodes(payload)
        lines: list[str] = []
        for item in nodes[: limits["max_nodes"]]:
            label, content = self._forward_node_parts(item)
            body = await self._render_forward_content(
                event, content, image_urls, depth, limits
            )
            body = " ".join(body.split()).strip()
            if len(body) > limits["node_max_chars"]:
                body = body[: limits["node_max_chars"]] + "…"
            lines.append(f"{label}: {body or '[空消息]'}")
        if len(nodes) > limits["max_nodes"]:
            lines.append(f"…（仅显示前 {limits['max_nodes']} 条）")
        text = "\n".join(lines).strip()
        if len(text) > limits["max_chars"]:
            text = text[: limits["max_chars"]].rstrip() + "…"
        return text

    @staticmethod
    def _repeat_float(value: Any, default: float) -> float:
        """Parse a repeat delay setting safely."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _maybe_schedule_repeat(self, event: AstrMessageEvent, messages: list) -> None:
        """Schedule a delayed group repeat after repeated identical text."""
        if event.get_message_type() != MessageType.GROUP_MESSAGE:
            return
        if self._is_blocked(event):
            return
        config = self.config.get("repeat") or {}
        if not isinstance(config, dict) or not bool(config.get("enabled", True)):
            return
        state = self._repeat_states.setdefault(
            event.unified_msg_origin,
            {
                "last_text": "",
                "count": 0,
                "triggered": False,
                "cooldown_until": 0.0,
                "chance": 0.0,
            },
        )
        text_parts: list[str] = []
        has_non_plain = False
        for comp in messages:
            if isinstance(comp, Plain):
                text_parts.append(str(comp.text or ""))
            else:
                has_non_plain = True
        text = "".join(text_parts).strip()
        if has_non_plain or not text or len(text) > 200:
            state["last_text"] = ""
            state["count"] = 0
            state["triggered"] = False
            return
        now = time.time()
        if text == state.get("last_text"):
            state["count"] = int(state.get("count", 0)) + 1
        else:
            state["last_text"] = text
            state["count"] = 1
            state["triggered"] = False
            state["chance"] = 0.0
        try:
            threshold = int(config.get("threshold", 2))
        except (TypeError, ValueError):
            threshold = 2
        threshold = max(2, threshold)
        if state["count"] < threshold:
            return
        if state.get("triggered"):
            return
        cooldown_until = self._repeat_float(state.get("cooldown_until"), 0.0)
        if now < cooldown_until:
            return
        base_chance = min(
            1.0, max(0.0, self._repeat_float(config.get("base_probability"), 0.2))
        )
        chance = self._repeat_float(state.get("chance"), 0.0)
        if chance <= 0.0:
            chance = base_chance
        chance = min(1.0, max(0.0, chance))
        if random.random() >= chance:
            growth_min = max(
                0.0,
                self._repeat_float(config.get("probability_growth_min"), 0.1),
            )
            growth_max = max(
                growth_min,
                self._repeat_float(config.get("probability_growth_max"), 0.1),
            )
            growth = random.uniform(growth_min, growth_max)
            state["chance"] = min(1.0, chance + growth)
            logger.debug(
                f"[smart_fish] repeat roll missed umo={event.unified_msg_origin} "
                f"chance={chance:g} next_chance={state['chance']:g}"
            )
            return
        state["triggered"] = True
        state["chance"] = 0.0
        delay_min = max(0.0, self._repeat_float(config.get("min_delay_seconds"), 1.5))
        delay_max = max(
            delay_min, self._repeat_float(config.get("max_delay_seconds"), 5.0)
        )
        delay = random.uniform(delay_min, delay_max) if delay_max > 0 else 0.0
        try:
            cooldown = max(0, int(config.get("cooldown_seconds", 60)))
        except (TypeError, ValueError):
            cooldown = 60
        state["cooldown_until"] = now + cooldown
        self_id = str(event.get_self_id() or "bot")
        task = asyncio.create_task(
            self._send_repeat(event.unified_msg_origin, text, delay, self_id)
        )
        self._repeat_tasks.add(task)
        task.add_done_callback(self._repeat_tasks.discard)

    async def _send_repeat(
        self, umo: str, text: str, delay: float, self_id: str
    ) -> None:
        """Wait the random delay and send one repeated group message."""
        if delay > 0:
            await asyncio.sleep(delay)
        config = self.config.get("repeat") or {}
        if not isinstance(config, dict) or not bool(config.get("enabled", True)):
            return
        try:
            sent = await self.context.send_message(umo, MessageChain().message(text))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - repeating is best-effort
            logger.warning(f"[smart_fish] repeat send failed for {umo}: {exc}")
            return
        if not sent:
            logger.warning(f"[smart_fish] repeat message was not sent for {umo}")
            return
        # Keep the bot aware of its own repeat in the in-memory context; the
        # core also persists outgoing group messages as BOT history.
        state = self._state(umo)
        state["recent"].append(f"[机器人] {self_id}: {text[:200]}")
        logger.info(f"[smart_fish] repeated group message umo={umo} text={text[:60]!r}")

    def _is_blocked(self, event: AstrMessageEvent) -> bool:
        """Return whether the blocklist suppresses this event's reply.

        Args:
            event: Incoming message or poke notice.

        Returns:
            True when a group, user or group-scoped user rule matches.
        """
        groups, users, pairs = _parse_blocklist(self.config.get("blocklist") or [])
        if not groups and not users and not pairs:
            return False
        group_id = str(event.get_group_id() or "")
        sender_id = str(event.get_sender_id())
        if sender_id in users:
            return True
        if not group_id:
            return False
        return group_id in groups or (group_id, sender_id) in pairs

    def is_group_blocked(self, session_id: str) -> bool:
        """Return whether proactive messages to this session are suppressed.

        Args:
            session_id: Group id of the session, or the user id when private.

        Returns:
            True when the whole session is covered by the blocklist.
        """
        groups, _, pairs = _parse_blocklist(self.config.get("blocklist") or [])
        return session_id in groups or any(
            group_id == session_id for group_id, _ in pairs
        )

    async def _handle_poke(self, event: AstrMessageEvent, messages: list):
        """Poke the sender back and reply with the recent group context.

        Args:
            event: Poke notice event.
            messages: Message chain carrying the poke component.

        Yields:
            Provider requests that produce replies through the pipeline.
        """
        self_id = str(event.get_self_id())
        sender = str(event.get_sender_id())
        poke = next((comp for comp in messages if isinstance(comp, Poke)), None)
        if poke is None or str(poke.target_id()) != self_id or sender == self_id:
            return
        if self._is_blocked(event):
            event.stop_event()
            logger.info(
                f"[smart_fish] blocked poke sender={sender} "
                f"group={event.get_group_id() or 'private'}"
            )
            return

        umo = event.unified_msg_origin
        state = self._state(umo)
        # Poke notices carry no text, so the platform history is the only way to
        # know what the group was talking about (including proactive messages
        # sent by other plugins).
        prior = await self._group_history(event, CONTEXT_MESSAGE_LIMIT) or list(
            state["recent"]
        )
        # Pokes run independently: aborting an in-flight reply could silently
        # drop a message that never got an answer.
        state["active_sender"] = sender

        poke_config = self.config.get("poke") or {}
        if poke_config.get("poke_back", True):
            bot = getattr(event, "bot", None)
            if bot is not None:
                try:
                    payload: dict[str, Any] = {"user_id": int(sender)}
                    if event.get_group_id():
                        payload["group_id"] = int(event.get_group_id())
                    await bot.call_action("send_poke", **payload)
                except Exception as exc:  # noqa: BLE001 - adapter errors must not break replies
                    logger.warning(f"[smart_fish] poke back failed: {exc}")

        if not poke_config.get("reply", True):
            return

        event.set_extra("_smart_fish", True)
        event.set_extra("_smart_fish_context", prior)
        event.set_extra("_smart_fish_sender", sender)
        event.set_extra("enable_streaming", False)

        # Poke notices carry no text, so the model must not guess group or user
        # IDs to poke back; the plugin handles the poke itself.
        group_id = event.get_group_id()
        scene = f"在群 {group_id} 里" if group_id else "私聊里"
        prompt = (
            f"[{event.get_sender_name()}({sender}) {scene}戳了戳你] "
            "不用调用任何工具戳回去，请结合最近的聊天记录用一句话回应。"
        )
        async with state.setdefault("generation_lock", asyncio.Lock()):
            conversation = await self._get_conversation(event)
            yield event.request_llm(prompt=prompt, conversation=conversation)

    @staticmethod
    def _is_video_file_name(name: str) -> bool:
        """Return True when a file name looks like a video attachment."""
        return Path(str(name or "")).suffix.lower() in VIDEO_SUFFIXES

    async def _probe_video_duration(self, ffprobe: str, path: str) -> float:
        """Read a video duration in seconds with ffprobe."""
        proc = await asyncio.create_subprocess_exec(
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await proc.communicate()
        try:
            duration = float((out or b"").decode(errors="ignore").strip())
        except ValueError:
            return 0.0
        return duration if duration > 0 else 9.0

    async def _extract_video_frames(self, path: str) -> list[str]:
        """Extract up to three evenly spaced frames from a video file."""
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            logger.warning(
                "[smart_fish] ffmpeg/ffprobe not found; cannot read video frames"
            )
            return []
        if not path or not Path(path).exists():
            logger.warning(f"[smart_fish] video file not found: {path}")
            return []
        try:
            duration = await self._probe_video_duration(ffprobe, path)
            if duration <= 1.0:
                times = [0.0]
            else:
                times = [
                    max(0.0, min(duration - 0.1, duration * fraction))
                    for fraction in (0.15, 0.5, 0.85)
                ]
            out_dir = (
                Path(get_astrbot_temp_path())
                / f"smart_fish_video_{uuid.uuid4().hex[:8]}"
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            frames: list[str] = []
            for index, seconds in enumerate(times, 1):
                out_path = out_dir / f"frame_{index:02d}.jpg"
                proc = await asyncio.create_subprocess_exec(
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{seconds:.2f}",
                    "-i",
                    path,
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=480:-2",
                    "-q:v",
                    "4",
                    str(out_path),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, err = await proc.communicate()
                if (
                    proc.returncode == 0
                    and out_path.exists()
                    and out_path.stat().st_size > 0
                ):
                    frames.append(str(out_path))
                else:
                    logger.warning(
                        "[smart_fish] video frame extraction failed: "
                        f"{err.decode(errors='ignore')[:200]}"
                    )
            return frames
        except Exception as exc:  # noqa: BLE001 - video parsing is best-effort
            logger.warning(f"[smart_fish] video read failed: {exc}")
            return []

    def _history_write_enabled(self) -> bool:
        """Return whether captions should be written to persisted history."""
        config = self.config.get("image_to_text") or {}
        return bool(config.get("write_group_history", True))

    @staticmethod
    def _trim_history_text(text: str, limit: int) -> str:
        """Collapse whitespace and truncate a persisted caption."""
        compact = " ".join(str(text or "").split())
        if len(compact) <= limit:
            return compact
        return compact[: limit - 1] + "…"

    def _history_description(self, entry: dict[str, Any], captions: list[str]) -> str:
        """Build the stored description for one image or video placeholder."""
        indices = entry.get("caption_indices") or []
        is_video = entry.get("kind") == "video"
        per_limit = 60 if is_video else 120
        pieces: list[str] = []
        for index in indices:
            if not isinstance(index, int) or not 0 <= index < len(captions):
                continue
            text = self._trim_history_text(captions[index], per_limit)
            if text:
                pieces.append(text)
        if not pieces:
            return ""
        description = "；".join(pieces) if is_video else pieces[0]
        return self._trim_history_text(description, 160)

    async def _get_history_record(
        self,
        manager: Any,
        history_id: int,
        platform_id: str,
        umo: str,
    ) -> Any:
        """Fetch one persisted group history row by ID."""
        db = getattr(manager, "db", None)
        getter = getattr(db, "get_platform_message_history_by_id", None)
        if callable(getter):
            return await getter(history_id)
        records = await manager.get(
            platform_id=platform_id,
            user_id=umo,
            page_size=50,
        )
        for record in records:
            if getattr(record, "id", None) == history_id:
                return record
        return None

    async def _write_persisted_group_history(
        self,
        pending: dict[str, Any],
        captions: list[str],
    ) -> None:
        """Backfill OCR captions into persisted group message history rows."""
        items = list(pending.get("history") or [])
        pending["history"] = []
        if not items:
            return
        if not self._history_write_enabled():
            return
        manager = getattr(self.context, "message_history_manager", None)
        if manager is None:
            return
        for item in items:
            history_id = item.get("history_id")
            if not isinstance(history_id, int) or isinstance(history_id, bool):
                continue
            try:
                record = await self._get_history_record(
                    manager,
                    history_id,
                    str(item.get("platform_id") or ""),
                    str(item.get("umo") or ""),
                )
                if record is None:
                    continue
                content = getattr(record, "content", None)
                if not isinstance(content, dict):
                    continue
                content = copy.deepcopy(content)
                parts = content.get("message")
                if not isinstance(parts, list):
                    continue
                changed = False
                for entry in item.get("entries") or []:
                    part_index = entry.get("part_index")
                    if not isinstance(part_index, int) or not 0 <= part_index < len(
                        parts
                    ):
                        continue
                    part = parts[part_index]
                    if (
                        not isinstance(part, dict)
                        or str(part.get("type", "")).lower() != "plain"
                    ):
                        continue
                    placeholder = str(entry.get("placeholder") or "")
                    if placeholder and str(part.get("text", "")) != placeholder:
                        continue
                    description = self._history_description(entry, captions)
                    if not description:
                        continue
                    label = "视频" if entry.get("kind") == "video" else "图片"
                    part["text"] = f"[{label}: {description}]"
                    changed = True
                if changed:
                    await manager.update(history_id, content=content)
            except Exception as exc:  # noqa: BLE001 - history backfill is best-effort
                logger.debug(
                    f"[smart_fish] persisted history description update failed: {exc}"
                )

    async def _handle_message(self, event: AstrMessageEvent, messages: list):
        """Judge, debounce and forward a user message to the LLM pipeline.

        Args:
            event: Incoming message event.
            messages: Message chain of the event.

        Yields:
            Provider requests that produce replies through the pipeline.
        """
        umo = event.unified_msg_origin
        sender = str(event.get_sender_id())
        text = event.message_str.strip()
        if self._is_blocked(event):
            event.stop_event()
            logger.info(
                f"[smart_fish] blocked message sender={sender} "
                f"group={event.get_group_id() or 'private'}"
            )
            return

        image_urls: list[str] = []
        parts: list[str] = []
        has_video = False
        card_texts: list[str] = []
        forward_texts: list[str] = []
        forward_index = 0
        forward_config = self._forward_config()
        media_entries: list[dict[str, Any]] = []
        part_index = 0
        for comp in messages:
            if isinstance(comp, Plain):
                if str(comp.text):
                    part_index += 1
                parts.append(comp.text)
            elif isinstance(comp, Image):
                slot_index = part_index
                part_index += 1
                parts.append("[图片]")
                try:
                    path = await comp.convert_to_file_path()
                    caption_index = len(image_urls)
                    image_urls.append(path)
                    media_entries.append(
                        {
                            "part_index": slot_index,
                            "kind": "image",
                            "placeholder": "[Image]",
                            "caption_indices": [caption_index],
                        }
                    )
                    if comp.url:
                        self._image_url_by_path[path] = str(comp.url)
                except Exception as exc:  # noqa: BLE001 - skip unreachable images
                    logger.warning(f"[smart_fish] image download failed: {exc}")
            elif isinstance(comp, Video) or (
                isinstance(comp, File)
                and self._is_video_file_name(getattr(comp, "name", ""))
            ):
                slot_index = part_index
                part_index += 1
                placeholder = "[Video]" if isinstance(comp, Video) else "[File]"
                has_video = True
                parts.append("[视频]")
                try:
                    video_path = (
                        await comp.convert_to_file_path()
                        if isinstance(comp, Video)
                        else await comp.get_file()
                    )
                except Exception as exc:  # noqa: BLE001 - skip unreachable videos
                    logger.warning(f"[smart_fish] video download failed: {exc}")
                    video_path = ""
                if video_path:
                    frame_start = len(image_urls)
                    frames = await self._extract_video_frames(video_path)
                    if frames:
                        image_urls.extend(frames)
                        media_entries.append(
                            {
                                "part_index": slot_index,
                                "kind": "video",
                                "placeholder": placeholder,
                                "caption_indices": list(
                                    range(frame_start, frame_start + len(frames))
                                ),
                            }
                        )
            elif isinstance(comp, File):
                part_index += 1
                file_name = str(getattr(comp, "name", "") or "")
                parts.append(f"[文件:{file_name}]" if file_name else "[文件]")
            elif isinstance(comp, At):
                part_index += 1
                parts.append(f"@{comp.name or comp.qq}")
            elif isinstance(comp, Reply):
                part_index += 1
                parts.append("[引用]")
            elif isinstance(comp, Json):
                part_index += 1
                card_text = self._format_json_card(getattr(comp, "data", None))
                parts.append(card_text or "[卡片]")
                if card_text:
                    card_texts.append(card_text)
            elif isinstance(comp, Forward):
                part_index += 1
                if not forward_config["enabled"]:
                    forward_text = "合并转发消息（未展开）"
                    parts.append(forward_text)
                    forward_texts.append(forward_text)
                    continue
                forward_id = self._raw_forward_id(event, comp, forward_index)
                forward_index += 1
                forward_text = ""
                if forward_id:
                    payload = await self._fetch_forward_payload(event, forward_id)
                    if payload is not None:
                        forward_urls: list[str] = []
                        body = await self._render_forward_payload(
                            event, payload, forward_urls, 0, forward_config
                        )
                        if body:
                            forward_text = f"合并转发消息：\n{body}"
                        for url in forward_urls:
                            downloaded = await self._download_forward_image(
                                url, forward_config["max_image_bytes"]
                            )
                            if downloaded:
                                image_urls.append(downloaded)
                if not forward_text:
                    forward_text = "合并转发消息（内容读取失败）"
                parts.append(forward_text)
                forward_texts.append(forward_text)
            elif isinstance(comp, Node | Nodes):
                part_index += 1
                forward_text = (
                    self._format_forward_components(comp, forward_config)
                    if forward_config["enabled"]
                    else "合并转发消息（未展开）"
                )
                parts.append(forward_text)
                forward_texts.append(forward_text)
            else:
                part_index += 1
        preview = "".join(parts).strip()
        if not preview and not image_urls and not has_video:
            return

        state = self._state(umo)
        content = preview or "[非文本消息]"
        state["recent"].append(f"{event.get_sender_name()}({sender}): {content}")
        # Platform history also covers proactive messages sent by other plugins,
        # which never reach this handler. The in-memory window is the fallback
        # when the history API is unavailable.
        history = await self._group_history(event, CONTEXT_MESSAGE_LIMIT)
        if history and history[-1].endswith(content):
            history.pop()
        prior = history or list(state["recent"])[:-1]

        global_config = self.context.get_config(umo=umo) or {}
        master_config = self.config.get("master") or {}
        master_ids: list[str] = []
        if master_config.get("enabled", True):
            master_ids = [str(item) for item in master_config.get("ids") or []]
            if not master_ids:
                master_ids = [
                    str(item) for item in global_config.get("admins_id") or []
                ]
        is_master = sender in master_ids

        at_bot = any(
            isinstance(comp, At) and str(comp.qq) == str(event.get_self_id())
            for comp in messages
        )
        quote_bot = any(
            isinstance(comp, Reply) and str(comp.sender_id) == str(event.get_self_id())
            for comp in messages
        )
        aliases = [
            str(alias) for alias in self.config.get("bot_aliases") or [] if str(alias)
        ]
        wake_prefixes = [
            str(prefix) for prefix in global_config.get("wake_prefix") or []
        ]
        directed_reasons: list[str] = []
        if event.is_private_chat():
            directed_reasons.append("private")
        if at_bot:
            directed_reasons.append("at")
        if quote_bot:
            directed_reasons.append("quote")
        directed_reasons.extend(
            f"alias:{alias}" for alias in aliases if alias and alias in text
        )
        if event.is_at_or_wake_command and any(
            prefix.strip() for prefix in wake_prefixes
        ):
            directed_reasons.append("wake")
        if is_master and bool(master_config.get("always_reply", True)):
            directed_reasons.append("master")
        directed = bool(directed_reasons)

        # Directed messages are answered independently. Stopping other
        # generations would also mark messages still waiting for judgement as
        # aborted, so two messages that arrive close together answer nothing.
        if directed:
            state["active_sender"] = ""

        pending = state["pending"].setdefault(
            sender,
            {
                "seq": 0,
                "texts": [],
                "images": [],
                "carried": [],
                "history": [],
                "task": None,
            },
        )
        pending["seq"] += 1
        sequence = pending["seq"]
        if text:
            pending["texts"].append(text)
        for extra_text in (*card_texts, *forward_texts):
            if extra_text and extra_text not in text:
                pending["texts"].append(extra_text)
        if has_video:
            pending["texts"].append("[视频]")
        image_base = len(pending["images"])
        pending["images"].extend(image_urls)
        history_id = event.get_extra("_current_platform_message_history_id")
        if media_entries and isinstance(history_id, int):
            pending.setdefault("history", []).append(
                {
                    "history_id": history_id,
                    "platform_id": event.get_platform_id(),
                    "umo": umo,
                    "entries": [
                        {
                            **entry,
                            "caption_indices": [
                                image_base + index for index in entry["caption_indices"]
                            ],
                        }
                        for entry in media_entries
                    ],
                }
            )

        # A newer message supersedes a judgement that is still running for this
        # sender. Its text stays buffered so the next answer merges both.
        judge_task = pending.get("task")
        if judge_task is not None and not judge_task.done():
            judge_task.cancel()
            logger.info("[smart_fish] judgement cancelled by a newer message")
        pending["task"] = None

        # A new image supersedes the sender's running reply immediately instead
        # of waiting for its own OCR and wake-word check. This stops the old
        # generation before it starts sending, so both images can be merged into
        # one reply without adding a waiting window.
        if image_urls:
            active = state.get("generation")
            if (
                active is not None
                and active.get("sender") == sender
                and not active.get("superseded")
                and not active.get("finished")
            ):
                active["superseded"] = True
                pending["carried"].append(
                    {
                        "prompt": active["prompt"],
                        "ocr_text": active["ocr_text"],
                        "image_urls": list(active["image_urls"]),
                    }
                )
                old_event = active["event"]
                old_event.set_extra("_smart_fish_superseded", True)
                old_event.set_extra("agent_stop_requested", True)
                old_event.stop_event()

        debounce_config = self.config.get("debounce") or {}
        if debounce_config.get("enabled", True):
            try:
                seconds = max(float(debounce_config.get("seconds", 1.5)), 0.0)
            except (TypeError, ValueError):
                seconds = 1.5
            if seconds:
                await asyncio.sleep(seconds)

        if pending["seq"] != sequence:
            # A newer message from this sender is still waiting, let it answer.
            return

        text_part = "\n".join(pending["texts"]).strip()
        # Client placeholders such as "[QQ component|QQ表情包]" are not real text,
        # so they are stripped before reaching the model or the judge.
        readable = re.sub(r"\[[^\]]*\]", "", text_part).strip()
        reply_images = list(pending["images"])
        judge_config = self.config.get("judge") or {}
        ocr_config = self.config.get("image_to_text") or {}
        ocr_enabled = bool(ocr_config.get("enabled", True))
        if event.is_private_chat():
            # When private takeover is off, raw images go back to the core
            # pipeline for its own captioning or multimodal handling.
            ocr_enabled = ocr_enabled and bool(ocr_config.get("private_enabled", True))

        # Images never go to the judge. They are converted to text first
        # (including addressed messages and private chats, unless private
        # takeover is off), so the session model normally receives one
        # consistent description instead of raw images.
        captions: list[str] = []
        if reply_images and ocr_enabled:
            captions = await self._image_to_text(event, reply_images)
        ocr_text = "\n".join(caption for caption in captions if caption).strip()
        if captions:
            await self._write_persisted_group_history(pending, captions)
        # Store the converted description in the in-memory window so later
        # judgements and proactive topics see image content, like group history.
        # Captions are paired with placeholders by position, so a failed image
        # keeps its bare placeholder instead of shifting later descriptions.
        if ocr_text:
            prefix = f"{event.get_sender_name()}({sender}): "
            recent = state["recent"]
            if recent and recent[-1].startswith(prefix):
                pieces = recent[-1][len(prefix) :].split("[图片]")
                placeholders = pieces[1:]
                # Pending images may cover several merged messages; only the
                # descriptions of the last message belong to its history line.
                offset = max(len(captions) - len(placeholders), 0)
                recorded = pieces[0]
                for index, piece in enumerate(placeholders):
                    position = offset + index
                    caption = captions[position] if position < len(captions) else ""
                    label = " ".join(caption.split())
                    recorded += (f"[图片: {label}]" if label else "[图片]") + piece
                recent[-1] = prefix + recorded
        # Drop URL mappings for images that were never converted (for example
        # when conversion is disabled).
        for path in reply_images:
            self._image_url_by_path.pop(path, None)

        video_present = "[视频]" in text_part
        prompt_parts = []
        if video_present:
            prompt_parts.append("[用户发送了视频]")
        prompt_parts.extend(part for part in (readable, ocr_text) if part)
        prompt = "\n".join(prompt_parts).strip()
        if not prompt:
            prompt = "[用户发送了图片]" if reply_images else "[用户发送了非文本消息]"
        image_only = (
            bool(reply_images) and not readable and not ocr_text and not video_present
        )

        if pending["seq"] != sequence:
            # A newer message arrived while converting images, let it answer.
            return

        publish_ocr = True
        if reply_images and not directed and ocr_enabled:
            wake_words = [
                str(word) for word in ocr_config.get("wake_words") or [] if str(word)
            ]
            hit = next((word for word in wake_words if word in ocr_text), "")
            if not hit:
                if pending["carried"]:
                    logger.info(
                        "[smart_fish] image text has no wake word; "
                        "restoring interrupted reply"
                    )
                    # The unrelated image must not reach the model, but the reply
                    # interrupted when the image arrived still has to be sent.
                    prompt = ""
                    readable = ""
                    ocr_text = ""
                    reply_images = []
                    image_only = False
                    publish_ocr = False
                    directed_reasons.append("restore_carried")
                    directed = True
                else:
                    logger.info(
                        "[smart_fish] image text has no wake word, ignored"
                        f" text={ocr_text[:80]!r}"
                    )
                    record_id = self._record_judgement(
                        {
                            "mode": "image",
                            "reason": "no_wake_word",
                            "session": event.unified_msg_origin,
                            "sender": f"{event.get_sender_name()}({event.get_sender_id()})",
                            "message": readable or "[图片]",
                            "request": {"image_text": ocr_text},
                            "response": "",
                            "result": False,
                        }
                    )
                    event.set_extra("_smart_fish_record_id", record_id)
                    if pending["seq"] == sequence:
                        pending["texts"].clear()
                        pending["images"].clear()
                        pending["carried"].clear()
                        pending["history"].clear()
                    return
            else:
                directed_reasons.append(f"image_wake:{hit}")
                directed = True

        if directed:
            logger.info(
                f"[smart_fish] reply without judgement"
                f" reason={','.join(directed_reasons)} message={prompt[:40]!r}"
            )
            if reply_images:
                record_id = self._record_judgement(
                    {
                        "mode": "image",
                        "reason": ",".join(directed_reasons),
                        "session": event.unified_msg_origin,
                        "sender": f"{event.get_sender_name()}({event.get_sender_id()})",
                        "message": readable or "[图片]",
                        "request": {"image_text": ocr_text},
                        "response": "",
                        "result": True,
                    }
                )
                event.set_extra("_smart_fish_record_id", record_id)
        elif image_only:
            # Without converted text the image cannot be judged, reply directly.
            logger.info(
                "[smart_fish] image without readable text, replying without judgement"
            )
            record_id = self._record_judgement(
                {
                    "mode": "image",
                    "reason": "image_only",
                    "session": event.unified_msg_origin,
                    "sender": f"{event.get_sender_name()}({event.get_sender_id()})",
                    "message": readable or "[图片]",
                    "request": {"image_text": ocr_text},
                    "response": "",
                    "result": True,
                }
            )
            event.set_extra("_smart_fish_record_id", record_id)
        elif not readable and not ocr_text:
            logger.info("[smart_fish] message without text, replying without judgement")
        elif judge_config.get("enabled", True):
            judge_task = asyncio.create_task(self._judge(event, prior, prompt))
            pending["task"] = judge_task
            try:
                addressed = await judge_task
            except asyncio.CancelledError:
                logger.info("[smart_fish] judgement cancelled by a newer message")
                return
            finally:
                if pending.get("task") is judge_task:
                    pending["task"] = None
            if not addressed:
                logger.debug(
                    f"[smart_fish] ignored message not addressed to bot: {prompt[:40]}"
                )
                if pending["seq"] == sequence:
                    pending["texts"].clear()
                    pending["images"].clear()
                    pending["carried"].clear()
                    pending["history"].clear()
                return

        if pending["seq"] != sequence:
            # A newer message arrived while judging; it will merge and answer.
            return

        # A confirmed reply supersedes the same sender's reply that is still
        # generating. Move that turn's prompt into this buffer so the regenerated
        # reply covers both messages, then stop only the old generation. Other
        # events waiting in debounce or judgement are left untouched.
        active = state.get("generation")
        if (
            active is not None
            and active.get("sender") == sender
            and not active.get("superseded")
            and not active.get("finished")
        ):
            active["superseded"] = True
            pending["carried"].append(
                {
                    "prompt": active["prompt"],
                    "ocr_text": active["ocr_text"],
                    "image_urls": list(active["image_urls"]),
                }
            )
            old_event = active["event"]
            old_event.set_extra("_smart_fish_superseded", True)
            old_event.set_extra("agent_stop_requested", True)
            old_event.stop_event()

        state["active_sender"] = sender
        event.set_extra("_smart_fish", True)
        event.set_extra("_smart_fish_context", prior)
        event.set_extra("_smart_fish_sender", sender)
        event.set_extra("enable_streaming", False)

        # The converted text already describes the images, so the session model
        # must not read them again (extra tokens and unsupported provider warnings).
        #
        # Turns of one session run one at a time: history is committed only when
        # a turn finishes, so a concurrent turn would build its context without
        # the running exchange and overwrite it on completion.
        async with state.setdefault("generation_lock", asyncio.Lock()):
            if pending["seq"] != sequence:
                # A newer message arrived while this turn waited in the queue. Its
                # prompt already merged this text, so it answers instead.
                return
            carried = list(pending["carried"])
            carried_prompts = [
                str(item.get("prompt") or "") for item in carried if item.get("prompt")
            ]
            ocr_parts = [str(item.get("ocr_text") or "") for item in carried]
            ocr_parts.append(ocr_text)
            merged_ocr = "\n".join(part for part in ocr_parts if part).strip()
            final_prompt = "\n".join(
                part for part in (*carried_prompts, prompt) if part
            ).strip()
            final_images: list[str] = []
            for item in carried:
                final_images.extend(item.get("image_urls") or [])
            if not ocr_text:
                final_images.extend(reply_images)
            final_images = list(dict.fromkeys(path for path in final_images if path))
            # Consume the buffered messages when the turn starts: a message sent
            # while this reply generates must not merge them a second time.
            pending["texts"].clear()
            pending["images"].clear()
            pending["carried"].clear()
            pending["history"].clear()
            if merged_ocr and publish_ocr:
                # Publish the converted description in the event text so plugins
                # that read ``message_str`` (memory recall, meme selection, notice
                # handlers) see the real content. Image components are left as is,
                # so consumers that need the original file keep working.
                event.message_str = "\n".join(
                    part for part in (event.message_str.strip(), merged_ocr) if part
                )
            record = {
                "event": event,
                "sender": sender,
                "prompt": final_prompt,
                "ocr_text": merged_ocr,
                "image_urls": list(final_images),
                "superseded": False,
                "finished": False,
            }
            state["generation"] = record
            try:
                conversation = await self._get_conversation(event)
                yield event.request_llm(
                    prompt=final_prompt,
                    image_urls=final_images or None,
                    conversation=conversation,
                )
            finally:
                if state.get("generation") is record:
                    state["generation"] = None

        if state["active_sender"] == sender:
            state["active_sender"] = ""

    async def _group_history(self, event: AstrMessageEvent, limit: int) -> list[str]:
        """Read recent group chat lines from the platform history API.

        Messages sent proactively by other plugins never pass through this
        plugin, so the in-memory window misses them and replies to those
        messages look unrelated. The platform history is complete, so it is
        preferred whenever it can be fetched.

        Args:
            event: Event used to resolve the bot client and the group id.
            limit: Maximum number of history messages to convert.

        Returns:
            Chat lines shaped as ``昵称(id): 内容`` in chronological order, or an
            empty list for private chats and failed requests.
        """
        group_id = event.get_group_id()
        bot = getattr(event, "bot", None)
        if not group_id or bot is None:
            return []
        try:
            data = await bot.call_action(
                "get_group_msg_history",
                group_id=int(group_id),
                count=max(limit, 1),
            )
        except Exception as exc:  # noqa: BLE001 - history is optional context
            logger.warning(f"[smart_fish] group history fetch failed: {exc}")
            return []
        raw_messages = data.get("messages") if isinstance(data, dict) else None
        if not isinstance(raw_messages, list):
            return []
        return format_history_lines(raw_messages, limit, self._image_caption)

    def _image_caption(self, image_url: str) -> str:
        """Return the cached description of an image URL, or an empty string.

        Args:
            image_url: Platform URL of the image in a history message.

        Returns:
            The converted description when the image was captioned before.
        """
        if not image_url:
            return ""
        return self._image_text_cache.get(f"{IMAGE_TEXT_URL_PREFIX}{image_url}", "")

    async def _judge(
        self,
        event: AstrMessageEvent,
        context_lines: list[str],
        message: str,
    ) -> bool:
        """Decide whether the message is addressed to the bot.

        Args:
            event: Event that triggered the judgement.
            context_lines: Recent group messages used as context.
            message: The user message to classify.

        Returns:
            True when the configured judge considers the message addressed to
            the bot.
        """
        sender_id = event.get_sender_id()
        sender_name = event.get_sender_name() or str(sender_id)
        # Label the current message like the context lines so the model knows
        # who is speaking.
        message = f"{sender_name}({sender_id}): {message}"
        judge_config = self.config.get("judge") or {}
        mode = str(judge_config.get("mode") or "llm").strip().lower()
        try:
            context_count = int(self.config.get("judge_context_count", 10))
        except (TypeError, ValueError):
            context_count = 10
        # A non-positive count means the judgement carries no chat history.
        lines = context_lines[-context_count:] if context_count > 0 else []
        context_text = "\n".join(lines) or "(none)"
        if mode == "decision":
            return await self._judge_decision(
                event, judge_config, context_text, message
            )

        started = time.perf_counter()
        template = str(judge_config.get("prompt") or DEFAULT_JUDGE_PROMPT)
        question = template.replace("{context}", context_text).replace(
            "{message}", message
        )
        provider = None
        provider_id = str(judge_config.get("llm_provider_id") or "").strip()
        if provider_id:
            candidate = self.context.get_provider_by_id(provider_id)
            if isinstance(candidate, Provider):
                provider = candidate
            else:
                logger.warning(
                    f"[smart_fish] judge provider {provider_id!r} is not a chat model"
                )
        if provider is None:
            provider = await self.context.get_using_provider_async(
                event.unified_msg_origin
            )

        try:
            threshold = float(judge_config.get("threshold", 0.5))
        except (TypeError, ValueError):
            threshold = 0.5

        answer = ""
        probability: float | None = None
        result = False
        error = ""
        if not isinstance(provider, Provider):
            error = "没有可用的对话模型"
            logger.warning("[smart_fish] no chat provider available for judgement")
        else:
            try:
                response = await provider.text_chat(
                    prompt=question,
                    persist=False,
                )
                answer = (response.completion_text or "").strip()
                match = re.search(r"\d+(?:\.\d+)?", answer)
                if match:
                    value = float(match.group())
                    # Accept both "0.83" and percentage answers such as "83%".
                    probability = min(
                        max(value / 100 if value > 1 else value, 0.0), 1.0
                    )
                elif answer.lower().startswith(("yes", "是", "true", "对")):
                    probability = 1.0
                elif answer.lower().startswith(("no", "否", "false", "不")):
                    probability = 0.0
                result = probability is not None and probability >= threshold
            except Exception as exc:  # noqa: BLE001 - judge failure means no reply
                error = str(exc)
                logger.warning(f"[smart_fish] judge request failed: {exc}")

        model = ""
        if isinstance(provider, Provider):
            try:
                model = str(provider.get_model() or "")
            except Exception:  # noqa: BLE001 - model name is informational only
                model = ""
        duration_ms = int((time.perf_counter() - started) * 1000)
        probability_text = "-" if probability is None else f"{probability:.3f}"
        logger.info(
            f"[smart_fish] LLM judge {'YES' if result else 'NO'}"
            f" p={probability_text} threshold={threshold:.2f}"
            f" answer={answer[:40]!r}"
            f" {duration_ms}ms message={message[:60]!r}"
            + (f" error={error}" if error else "")
        )
        record_id = self._record_judgement(
            {
                "mode": "llm",
                "platform": "",
                "endpoint": "",
                "provider": provider_id,
                "model": model,
                "threshold": threshold,
                "session": event.unified_msg_origin,
                "sender": f"{event.get_sender_name()}({event.get_sender_id()})",
                "message": message[:500],
                "request": {
                    "prompt": question,
                },
                "response": answer,
                "probability": probability,
                "result": result,
                "error": error,
                "duration_ms": duration_ms,
            }
        )
        event.set_extra("_smart_fish_record_id", record_id)
        return result

    async def _request_decision(
        self,
        judge_config: dict,
        context_text: str,
        message: str,
    ) -> dict[str, Any]:
        """Send a JEV decision request using the configured platform and keys.

        Args:
            judge_config: The ``judge`` section of the plugin config.
            context_text: Recent group messages used as context.
            message: The user message to classify.

        Returns:
            Details of the request attempt: platform, endpoint, model,
            threshold, request payload, response text, probability, error,
            attempt count and duration in milliseconds.
        """
        started = time.perf_counter()
        platform = str(judge_config.get("platform") or "tokenrhythm").strip().lower()
        if platform not in DECISION_PLATFORMS:
            platform = "tokenrhythm"
        preset = DECISION_PLATFORMS[platform]
        raw_keys = judge_config.get(f"{platform}_api_key") or []
        if isinstance(raw_keys, str):
            # Legacy configs stored comma-separated keys in a string field.
            api_keys = [key.strip() for key in raw_keys.split(",") if key.strip()]
        elif isinstance(raw_keys, list):
            api_keys = [str(key).strip() for key in raw_keys if str(key).strip()]
        else:
            api_keys = []
        endpoint = str(judge_config.get(f"{platform}_api_base") or "").strip()
        endpoint = (endpoint or preset["base"]).rstrip("/")
        if not endpoint.endswith(preset["path"]):
            endpoint += preset["path"]
        model_id = (
            str(judge_config.get(f"{platform}_model_id") or "").strip()
            or preset["model"]
        )
        question = str(
            judge_config.get("decision_question") or DEFAULT_DECISION_QUESTION
        )
        try:
            threshold = float(judge_config.get("threshold", 0.5))
        except (TypeError, ValueError):
            threshold = 0.5
        try:
            max_retries = int(judge_config.get("decision_max_retries", 2))
        except (TypeError, ValueError):
            max_retries = 2
        max_retries = max(0, min(max_retries, 10))
        attempts = max_retries + 1

        state_text = f"最近群聊：\n{context_text}\n\n当前消息：\n{message}"
        payload: dict[str, Any] = {
            "model": model_id,
            "input" if platform == "google" else "state": state_text,
            "questions": {"directed": {"type": "noul", "instructions": question}},
        }

        request_info: dict[str, Any] = dict(payload)
        request_info["threshold"] = threshold

        response_text = ""
        probability: float | None = None
        error = ""
        attempts_used = 0
        if not api_keys:
            error = "未配置 API Key"
            logger.warning("[smart_fish] decision judge enabled but api_key is empty")
        else:
            start_index = self._decision_key_index.get(platform, 0) % len(api_keys)
            timeout = aiohttp.ClientTimeout(total=20)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                for attempt in range(attempts):
                    attempts_used = attempt + 1
                    key_index = (start_index + attempt) % len(api_keys)
                    key = api_keys[key_index]
                    headers = (
                        {"x-goog-api-key": key}
                        if platform == "google"
                        else {"Authorization": f"Bearer {key}"}
                    )
                    response_text = ""
                    error = ""
                    try:
                        async with session.post(
                            endpoint, json=payload, headers=headers
                        ) as response:
                            response_text = await response.text()
                            if response.status != 200:
                                error = f"HTTP {response.status}"
                    except (aiohttp.ClientError, TimeoutError) as exc:
                        error = str(exc)
                    if not error:
                        try:
                            probability = float(
                                json.loads(response_text)["answers"]["directed"]["noul"]
                            )
                            # Keep using the key that worked for the next request.
                            self._decision_key_index[platform] = key_index
                            logger.debug(
                                f"[smart_fish] decision probability={probability:.3f} "
                                f"threshold={threshold}"
                            )
                            break
                        except (ValueError, KeyError, TypeError):
                            error = "无法解析 answers.directed.noul"
                    logger.warning(
                        f"[smart_fish] decision judge attempt {attempt + 1}/{attempts} "
                        f"key {key_index + 1}/{len(api_keys)} failed: {error}"
                        + (f" {response_text[:200]}" if response_text else "")
                    )
                else:
                    # No key worked in this request; resume from the next key
                    # on the following request instead of retrying the same ones.
                    self._decision_key_index[platform] = (start_index + attempts) % len(
                        api_keys
                    )

        duration_ms = int((time.perf_counter() - started) * 1000)
        return {
            "platform": platform,
            "endpoint": endpoint,
            "model": model_id,
            "threshold": threshold,
            "request": request_info,
            "response": response_text,
            "probability": probability,
            "error": error,
            "attempts": attempts_used,
            "duration_ms": duration_ms,
        }

    async def _judge_decision(
        self,
        event: AstrMessageEvent,
        judge_config: dict,
        context_text: str,
        message: str,
    ) -> bool:
        """Call a JEV-style decision API and read the yes/no probability.

        Args:
            event: Event that triggered the judgement.
            judge_config: The ``judge`` section of the plugin config.
            context_text: Recent group messages used as context.
            message: The user message to classify.

        Returns:
            True when the returned probability reaches the configured threshold.
        """
        call = await self._request_decision(judge_config, context_text, message)
        platform = call["platform"]
        probability = call["probability"]
        threshold = call["threshold"]
        error = call["error"]
        result = probability is not None and probability >= threshold
        duration_ms = call["duration_ms"]
        probability_text = (
            f"{probability:.3f}" if probability is not None else "unknown"
        )
        logger.info(
            f"[smart_fish] decision judge({platform}) "
            f"{'YES' if result else 'NO'} p={probability_text}"
            f" threshold={threshold:.2f}"
            f" {duration_ms}ms message={message[:60]!r}"
            + (f" error={error}" if error else "")
        )
        record_id = self._record_judgement(
            {
                "mode": "decision",
                "platform": platform,
                "endpoint": call["endpoint"],
                "provider": "",
                "model": call["model"],
                "threshold": threshold,
                "session": event.unified_msg_origin,
                "sender": f"{event.get_sender_name()}({event.get_sender_id()})",
                "message": message[:500],
                "request": call["request"],
                "response": call["response"][:4000],
                "probability": probability,
                "result": result,
                "error": error,
                "duration_ms": duration_ms,
            }
        )
        event.set_extra("_smart_fish_record_id", record_id)
        return result

    async def _image_to_text(
        self,
        event: AstrMessageEvent,
        image_urls: list[str],
    ) -> list[str]:
        """Convert attached images into text with the configured chat model.

        Args:
            event: Event used to resolve the provider and session.
            image_urls: Local paths of the images to convert.

        Returns:
            One description per input image in the same order; failed or
            skipped images keep an empty string so positions stay aligned.
        """
        config = self.config.get("image_to_text") or {}
        if not config.get("enabled", True) or not image_urls:
            return []

        provider = None
        provider_id = str(config.get("provider_id") or "").strip()
        if provider_id:
            candidate = self.context.get_provider_by_id(provider_id)
            if isinstance(candidate, Provider):
                provider = candidate
            else:
                logger.warning(
                    f"[smart_fish] image-to-text provider {provider_id!r} "
                    f"is not a chat model"
                )
        if provider is None:
            provider = await self.context.get_using_provider_async(
                event.unified_msg_origin
            )
        if not isinstance(provider, Provider):
            logger.warning("[smart_fish] no chat provider available for image to text")
            return []

        if event.is_private_chat():
            # Private chats can use a dedicated prompt so one-on-one captions
            # stay focused instead of matching the group wake-word format.
            prompt = str(config.get("private_prompt") or "").strip()
        else:
            prompt = str(config.get("prompt") or "").strip()
        prompt = prompt or DEFAULT_IMAGE_TO_TEXT_PROMPT

        # Montage settings: N cells per side means at most N x N sampled frames.
        try:
            montage_size = int(
                config.get("montage_max_size") or DEFAULT_MONTAGE_MAX_SIZE
            )
        except (TypeError, ValueError):
            montage_size = DEFAULT_MONTAGE_MAX_SIZE
        montage_size = max(400, min(montage_size, 4000))
        try:
            montage_grid = int(config.get("montage_grid") or DEFAULT_MONTAGE_GRID)
        except (TypeError, ValueError):
            montage_grid = DEFAULT_MONTAGE_GRID
        montage_grid = max(2, min(montage_grid, ANIMATION_MONTAGE_MAX_GRID))

        started = time.perf_counter()
        total = len(image_urls)
        cache = self._image_text_cache
        cache_enabled = bool(config.get("cache_enabled", True))

        async def convert(index: int, path: str) -> tuple[str, bool]:
            """Convert one image.

            Args:
                index: 1-based position used in log messages.
                path: Local path of the image to convert.

            Returns:
                The description, or an empty string on failure, plus whether a
                cached description was reused.
            """
            if not path:
                return "", False
            image_url = self._image_url_by_path.pop(path, "")
            # Reuse conversions for the exact same image bytes and prompt.
            cache_key = ""
            try:
                with open(path, "rb") as file:
                    digest = hashlib.sha256(file.read()).hexdigest()
                cache_key = f"{IMAGE_TEXT_CACHE_VERSION}:{digest}:{prompt}"
            except OSError as exc:
                logger.warning(f"[smart_fish] image {index}/{total} hash failed: {exc}")
            cached = cache.get(cache_key) if cache_enabled and cache_key else None
            if cached:
                if image_url and cache_enabled:
                    cache[f"{IMAGE_TEXT_URL_PREFIX}{image_url}"] = cached
                    self._save_image_text_cache()
                return cached, True
            # Animated images (GIF/WebP) are tiled into one time-sampled montage
            # so the caption model sees the whole sequence, not a single frame.
            prepared_path = path
            is_montage = False
            needs_cleanup = False
            montage = None
            try:
                montage = await asyncio.to_thread(
                    _build_animation_montage, path, montage_size, montage_grid
                )
            except Exception as exc:  # noqa: BLE001 - fall back to the core path
                logger.warning(
                    f"[smart_fish] image {index}/{total} montage failed: {exc}"
                )
            if montage is not None:
                prepared_path, is_montage = montage
                needs_cleanup = True
            else:
                try:
                    prepared = await prepare_model_image(
                        path,
                        max_size=IMAGE_MODEL_MAX_SIZE,
                        output_dir=Path(get_astrbot_temp_path()),
                    )
                except ImageInputTooLargeError as exc:
                    logger.warning(
                        f"[smart_fish] image {index}/{total} skipped as oversized: {exc}"
                    )
                    return "", False
                except Exception as exc:  # noqa: BLE001 - fall back to the raw file
                    logger.warning(
                        f"[smart_fish] image {index}/{total} prepare failed: {exc}"
                    )
                    prepared = None
                if prepared:
                    prepared_path, is_montage, needs_cleanup, _ = prepared
            request_prompt = prompt + ANIMATION_NOTICE if is_montage else prompt
            try:
                response = await provider.text_chat(
                    prompt=request_prompt,
                    image_urls=[prepared_path],
                    persist=False,
                )
                content = (response.completion_text or "").strip()
            except Exception as exc:  # noqa: BLE001 - keep replying without OCR
                logger.warning(
                    f"[smart_fish] image {index}/{total} to text failed: {exc}"
                )
                return "", False
            finally:
                if needs_cleanup:
                    Path(prepared_path).unlink(missing_ok=True)
            if content:
                if cache_enabled and cache_key:
                    cache[cache_key] = content
                    if image_url:
                        cache[f"{IMAGE_TEXT_URL_PREFIX}{image_url}"] = content
                    while len(cache) > self._cache_limit:
                        cache.pop(next(iter(cache)))
                    self._save_image_text_cache()
            else:
                logger.warning(
                    f"[smart_fish] image {index}/{total} to text returned nothing"
                )
            return content, False

        # Images are independent, so convert them concurrently: decoding runs in
        # worker threads and the caption requests overlap instead of queueing.
        results = await asyncio.gather(
            *(convert(index, path) for index, path in enumerate(image_urls, 1))
        )
        texts = [text for text, _ in results]
        cached_count = sum(1 for _, reused in results if reused)

        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            f"[smart_fish] image to text images={total} "
            f"converted={sum(1 for text in texts if text)}"
            f" cached={cached_count} {duration_ms}ms"
            f" provider={provider_id or 'session'}"
        )
        return texts

    @filter.llm_tool(name="query_astrbot_usage")
    async def query_astrbot_usage(self, event: AstrMessageEvent, days: int = 1) -> str:
        """查询 AstrBot 系统自身的模型调用统计（Token 总量、调用次数、成功率、今日用量、主要模型与会话、平台消息量）。当用户询问机器人今天用了多少 Token、模型调用了多少次、系统整体用量或消息量时调用；这是 AstrBot 记录的运行数据，与基元律动钱包余额（query_wallet_and_token）是两套不同的数据。

        Args:
            days (int): 统计最近 N 天（含今天），默认 1 天，范围 1-30
        """
        usage_config = self.config.get("astrbot_usage") or {}
        if not usage_config.get("enabled", True):
            return "查询失败：系统调用统计功能已关闭。"
        if usage_config.get("admin_only", True) and not event.is_admin():
            return "查询失败：当前用户没有权限查询系统调用统计。"

        try:
            days = min(max(int(days), 1), 30)
        except (TypeError, ValueError):
            days = 1
        # Imported lazily so an older core without these tables still loads.
        try:
            from sqlmodel import col, func, select

            from astrbot.core.db.po import PlatformStat, ProviderStat
        except ImportError:
            return "查询失败：当前 AstrBot 版本不提供调用统计数据。"

        local_tz = datetime.now().astimezone().tzinfo or UTC
        now_local = datetime.now(local_tz)
        range_start_local = (now_local - timedelta(days=days)).replace(
            minute=0, second=0, microsecond=0
        )
        today_start_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        query_start_utc = range_start_local.astimezone(UTC)

        try:
            async with self.context.get_db().get_db() as session:
                result = await session.execute(
                    select(ProviderStat)
                    .where(
                        ProviderStat.agent_type == "internal",
                        ProviderStat.created_at >= query_start_utc,
                    )
                    .order_by(col(ProviderStat.created_at).asc())
                )
                records = result.scalars().all()
                message_count = (
                    await session.execute(
                        select(func.coalesce(func.sum(PlatformStat.count), 0)).where(
                            # Platform stats store naive local timestamps.
                            PlatformStat.timestamp
                            >= range_start_local.replace(tzinfo=None)
                        )
                    )
                ).scalar_one()
        except Exception as exc:  # noqa: BLE001 - stats are optional context
            logger.warning(f"[smart_fish] astrbot usage query failed: {exc}")
            return "查询失败：读取统计数据库出错，可能是当前版本不支持该统计。"

        calls = 0
        success = 0
        tokens = 0
        input_other = 0
        input_cached = 0
        output = 0
        today_tokens = 0
        today_calls = 0
        by_model: dict[str, int] = {}
        by_session: dict[str, int] = {}
        for record in records:
            created_at = record.created_at
            # Stored timestamps are naive UTC, like the core dashboard reads them.
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=UTC)
            created_local = created_at.astimezone(local_tz)
            if created_local < range_start_local:
                continue
            record_tokens = int(
                record.token_input_other
                + record.token_input_cached
                + record.token_output
            )
            calls += 1
            if record.status != "error":
                success += 1
            tokens += record_tokens
            input_other += int(record.token_input_other)
            input_cached += int(record.token_input_cached)
            output += int(record.token_output)
            model = record.provider_model or "未知模型"
            by_model[model] = by_model.get(model, 0) + record_tokens
            session_name = record.umo or "未知会话"
            by_session[session_name] = by_session.get(session_name, 0) + record_tokens
            if created_local >= today_start_local:
                today_calls += 1
                today_tokens += record_tokens

        def readable(count: int) -> str:
            return f"{count / 10000:.1f} 万" if count >= 10000 else str(count)

        if calls:
            rate = success / calls * 100
            lines = [
                f"最近 {days} 天系统调用：Token {readable(tokens)}，"
                f"调用 {calls} 次，成功率 {rate:.0f}%。",
                f"其中输入 {readable(input_other)}、缓存命中 {readable(input_cached)}、"
                f"输出 {readable(output)}。",
            ]
        else:
            lines = [f"最近 {days} 天没有记录到模型调用。"]
        lines.append(f"今日 Token {readable(today_tokens)}，调用 {today_calls} 次。")

        if by_model:
            top_models = sorted(
                by_model.items(), key=lambda item: item[1], reverse=True
            )[:3]
            lines.append(
                "主要模型："
                + "、".join(f"{name} {readable(value)}" for name, value in top_models)
                + "。"
            )
        if by_session:
            top_sessions = sorted(
                by_session.items(), key=lambda item: item[1], reverse=True
            )[:3]
            lines.append(
                "主要会话："
                + "、".join(f"{name} {readable(value)}" for name, value in top_sessions)
                + "。"
            )
        if message_count:
            lines.append(f"同期平台消息 {int(message_count)} 条。")

        logger.info(
            f"[smart_fish] astrbot usage tool called by "
            f"{event.get_sender_name()} days={days} calls={calls}"
        )
        return "\n".join(lines)

    @filter.llm_tool(name="query_wallet_and_token")
    async def query_wallet_and_token(
        self, event: AstrMessageEvent, days: int = 7
    ) -> str:
        """查询基元律动钱包余额和最近用量（花费、Token、调用次数、主要模型）。当用户询问机器人钱包或者口袋还剩多少钱、余额、最近花了多少钱、吃了多少token或者花了多少token情况时调用。
        Args:
            days (int): 用量统计天数，统计最近 N 天（含今天），默认 7 天，范围 1-90
        """
        wallet_config = self.config.get("wallet") or {}
        if not wallet_config.get("enabled", True):
            return "查询失败：余额查询功能已关闭。"
        if not str(wallet_config.get("cookie") or "").strip():
            return "查询失败：还没有配置基元律动 Cookie，暂时查不到余额。"
        if wallet_config.get("admin_only", True) and not event.is_admin():
            return "查询失败：当前用户没有权限查询余额。"

        try:
            days = min(max(int(days), 1), 90)
        except (TypeError, ValueError):
            days = 7
        wallet, usage = await self._fetch_wallet_and_usage(days)
        if wallet is None and usage is None:
            return "查询失败：网络错误或登录 Cookie 已过期，暂时无法获取余额和用量。"

        lines: list[str] = []
        if wallet is None:
            lines.append("余额查询失败：Cookie 可能已过期。")
        else:
            balance = f"钱包余额 {float(wallet.get('availableBalanceCny') or 0):.2f} 元"
            frozen = float(wallet.get("frozenBalanceCny") or 0)
            if frozen > 0:
                balance += f"，冻结 {frozen:.2f} 元"
            debt = float(wallet.get("debtBalanceCny") or 0)
            if debt > 0:
                balance += f"，欠款 {debt:.2f} 元"
            lines.append(balance + "。")

        if usage is None:
            lines.append("用量查询失败：Cookie 可能已过期。")
        else:
            summary = usage.get("summary") or {}
            date_range = usage.get("range") or {}
            cost = float(summary.get("costCny") or 0)
            tokens = int(summary.get("tokens") or 0)
            input_tokens = int(summary.get("inputTokens") or 0)
            output_tokens = int(summary.get("outputTokens") or 0)
            calls = int(summary.get("calls") or 0)
            lines.append(
                f"最近 {days} 天（{date_range.get('startDate', '')} ~ "
                f"{date_range.get('endDate', '')}）花费 {cost:.2f} 元，"
                f"调用 {calls} 次，Token {tokens / 10000:.1f} 万"
                f"（输入 {input_tokens / 10000:.1f} 万 / "
                f"输出 {output_tokens / 10000:.1f} 万）。"
            )
            models = [
                item
                for item in usage.get("byModel") or []
                if isinstance(item, dict) and float(item.get("value") or 0) > 0
            ]
            if models:
                models.sort(
                    key=lambda item: float(item.get("value") or 0), reverse=True
                )
                parts = []
                for item in models[:3]:
                    value = float(item.get("value") or 0)
                    share = value / cost * 100 if cost else 0
                    label = item.get("label") or item.get("id") or "未知模型"
                    parts.append(f"{label} {value:.2f} 元（{share:.0f}%）")
                lines.append("主要模型：" + "、".join(parts) + "。")

        logger.info(
            f"[smart_fish] wallet tool called by {event.get_sender_name()} days={days}"
        )
        return "\n".join(lines)

    async def _fetch_wallet_and_usage(
        self, days: int
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Fetch the TokenRhythm wallet balance and usage overview.

        Both endpoints authenticate with the browser login cookie instead of an
        API key, so an expired cookie makes both requests fail.

        Args:
            days: Number of days covered by the usage overview, ending today.

        Returns:
            A ``(wallet, usage)`` pair. Either side is None when its request
            fails, so a partial result can still be reported.
        """
        cookie = str((self.config.get("wallet") or {}).get("cookie") or "").strip()
        if not cookie:
            return None, None
        today = datetime.now()
        start = today - timedelta(days=max(days, 1) - 1)
        usage_url = (
            "https://tokenrhythm.studio/api/usage/multimodal/overview"
            "?type=all&metric=cost&groupBy=model&fundingScope=WALLET"
            f"&range=custom&startDate={start:%Y-%m-%d}&endDate={today:%Y-%m-%d}"
        )
        headers = {"Cookie": cookie}
        wallet: dict[str, Any] | None = None
        usage: dict[str, Any] | None = None
        timeout = aiohttp.ClientTimeout(total=15)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(
                    "https://tokenrhythm.studio/api/wallet/summary",
                    headers=headers,
                ) as response:
                    body = await response.json(content_type=None)
                    if (
                        response.status == 200
                        and isinstance(body, dict)
                        and body.get("code") == 0
                    ):
                        wallet = body.get("data") or {}
                    else:
                        logger.warning(
                            f"[smart_fish] wallet API error {response.status}: "
                            f"{str(body)[:200]}"
                        )
                async with session.get(usage_url, headers=headers) as response:
                    body = await response.json(content_type=None)
                    if (
                        response.status == 200
                        and isinstance(body, dict)
                        and body.get("code") == 0
                    ):
                        usage = body.get("data") or {}
                    else:
                        logger.warning(
                            f"[smart_fish] usage API error {response.status}: "
                            f"{str(body)[:200]}"
                        )
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            logger.warning(f"[smart_fish] tokenrhythm query failed: {exc}")
        return wallet, usage

    async def _get_conversation(self, event: AstrMessageEvent):
        """Return the active conversation, creating one when it is missing.

        Args:
            event: Event used to resolve the session.

        Returns:
            The conversation object consumed by ``event.request_llm``.
        """
        manager = self.context.conversation_manager
        umo = event.unified_msg_origin
        conversation_id = await manager.get_curr_conversation_id(umo)
        if not conversation_id:
            conversation_id = await manager.new_conversation(
                umo, platform_id=event.get_platform_id()
            )
        return await manager.get_conversation(
            umo, conversation_id, create_if_not_exists=True
        )

    @filter.on_llm_request()
    async def inject_identity(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        """Inject owner identity and recent group context as temporary parts.

        Args:
            event: Event that triggered the LLM request.
            req: Provider request that is about to be sent.
        """
        if not event.get_extra("_smart_fish"):
            return

        umo = event.unified_msg_origin
        global_config = self.context.get_config(umo=umo) or {}
        master_config = self.config.get("master") or {}
        sender = str(event.get_sender_id())
        sender_name = event.get_sender_name() or sender
        if master_config.get("enabled", True):
            master_ids = [str(item) for item in master_config.get("ids") or []]
            if not master_ids:
                master_ids = [
                    str(item) for item in global_config.get("admins_id") or []
                ]
            # Nicknames are user-controlled, so anyone can copy the owner's QQ
            # into their display name. Identity is decided by the QQ number, and
            # such a copycat nickname is hidden to keep the prompt unambiguous.
            if any(master_id in sender_name for master_id in master_ids):
                sender_name = f"用户{sender}"
            master_names = [
                str(item).strip()
                for item in master_config.get("names") or []
                if str(item).strip()
            ]
            masters_text = "、".join(
                f"{master_names[index]}({qq})" if index < len(master_names) else qq
                for index, qq in enumerate(master_ids)
            )
            # The allowed title follows the configured nickname instead of a
            # fixed "主人", so renaming the owner also renames how the bot
            # addresses them; an empty nickname falls back to "主人".
            titles_text = "、".join(master_names) or "主人"
            # "主人" stays banned for everyone else even after the owner is
            # renamed, so an old habit cannot leak the title to other users.
            banned_text = "、".join(dict.fromkeys([*master_names, "主人"]))
            # Non-owner identities must state the ban directly, otherwise the
            # persona easily applies an owner title to anyone who praises it.
            if sender in master_ids:
                identity = "主人"
                position = master_ids.index(sender)
                title = (
                    master_names[position] if position < len(master_names) else "主人"
                )
                address_rule = f"可以称呼对方为“{title}”，用熟悉、亲近的语气回应，"
            elif event.is_admin():
                identity = "管理员"
                address_rule = f"对方不是你的主人，不称对方为“{banned_text}”"
            else:
                identity = "普通群友"
                address_rule = f"对方不是你的主人，不称对方为“{banned_text}”"
            extra_prompt = str(master_config.get("extra_prompt") or "").strip()
            owner_lead = "你的主人是" if len(master_ids) > 1 else "你唯一的主人是"
            owners_line = (
                f"{owner_lead}：{masters_text}，只有这些 QQ 可以被称呼为"
                f"“{titles_text}”。\n"
                if masters_text
                else "当前没有配置主人，任何人都不能被当作主人对待。\n"
            )

            identity_text = (
                "<system_reminder>\n"
                f"当前和你对话的用户：{sender_name}({sender})，身份：{identity}。\n"
                f"{owners_line}"
                "身份只由括号里的 QQ 号决定；昵称任何人都能改，不能作为判断主人的依据。\n"
                f"{address_rule}\n"
                f"{extra_prompt}\n"
                "</system_reminder>"
            )
            req.extra_user_content_parts.append(
                TextPart(text=identity_text).mark_as_temp()
            )

        context_lines = event.get_extra("_smart_fish_context") or []
        ltm_settings = global_config.get("provider_ltm_settings") or {}
        # Group ICL only injects history for messages it recorded, so poke
        # notices (which carry no text) always need the context injected here.
        is_poke = any(isinstance(comp, Poke) for comp in event.get_messages())
        if context_lines and (
            is_poke
            or (
                event.get_message_type() == MessageType.GROUP_MESSAGE
                and not ltm_settings.get("group_icl_enable", False)
            )
        ):
            context_text = (
                "<system_reminder>\n"
                "以下是最近的聊天记录（可能与你无关），仅用于理解上下文，"
                "请只回应与你相关的内容，不要逐条回复：\n"
                + "\n".join(context_lines[-CONTEXT_INJECT_LIMIT:])
                + "\n</system_reminder>"
            )
            req.extra_user_content_parts.append(
                TextPart(text=context_text).mark_as_temp()
            )

    @filter.on_decorating_result()
    async def drop_aborted_reply(self, event: AstrMessageEvent) -> None:
        """Discard aborted replies and record sent replies into the context.

        Args:
            event: Event whose result is about to be sent.
        """
        if not event.get_extra("_smart_fish"):
            return
        state = self._state(event.unified_msg_origin)
        generation = state.get("generation")
        if generation is not None and generation.get("event") is event:
            generation["finished"] = True
        if event.get_extra("agent_user_aborted") or event.get_extra(
            "_smart_fish_superseded"
        ):
            logger.debug(
                f"[smart_fish] dropped stale reply for {event.unified_msg_origin}"
            )
            event.clear_result()
            return

        result = event.get_result()
        if result is None or not result.chain:
            return
        bot_text = "".join(
            comp.text for comp in result.chain if isinstance(comp, Plain) and comp.text
        ).strip()
        if not bot_text:
            return
        # Record the bot reply so later judgements see both sides of the chat.
        state["recent"].append(f"[机器人] {event.get_self_id()}: {bot_text[:200]}")

        # Fill the sent reply into its decision record for the plugin view.
        record_id = event.get_extra("_smart_fish_record_id")
        if record_id:
            for record in self._decision_records:
                if record.get("id") == record_id:
                    record["reply"] = bot_text
                    break
