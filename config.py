import dotenv
import math
import os

dotenv.load_dotenv()

BOT_TOKEN = (os.getenv("BOT_TOKEN") or "").strip()
WS_PORT = int(os.getenv("WS_PORT"))
NAPCAT_WS_URL = f"{os.getenv('WS_URL').strip()}:{WS_PORT}"

try:
    WS_SEND_INTERVAL_SECONDS = float(os.getenv("WS_SEND_INTERVAL_SECONDS", "2"))
except ValueError:
    WS_SEND_INTERVAL_SECONDS = 2.0
if not math.isfinite(WS_SEND_INTERVAL_SECONDS) or WS_SEND_INTERVAL_SECONDS < 0:
    WS_SEND_INTERVAL_SECONDS = 2.0

try:
    RANDOM_INTERJECTION_PROBABILITY = float(
        os.getenv("RANDOM_INTERJECTION_PROBABILITY", "0")
    )
except ValueError:
    RANDOM_INTERJECTION_PROBABILITY = 0.0
if not math.isfinite(RANDOM_INTERJECTION_PROBABILITY):
    RANDOM_INTERJECTION_PROBABILITY = 0.0
RANDOM_INTERJECTION_PROBABILITY = min(max(RANDOM_INTERJECTION_PROBABILITY, 0.0), 1.0)

# 随机插话触发后分流到「新鲜事分享」事件的概率（其余为普通插话），0~1
try:
    INTERJECTION_FRESH_EVENT_PROB = float(
        os.getenv("INTERJECTION_FRESH_EVENT_PROB", "0.25")
    )
except ValueError:
    INTERJECTION_FRESH_EVENT_PROB = 0.25
if not math.isfinite(INTERJECTION_FRESH_EVENT_PROB):
    INTERJECTION_FRESH_EVENT_PROB = 0.25
INTERJECTION_FRESH_EVENT_PROB = min(max(INTERJECTION_FRESH_EVENT_PROB, 0.0), 1.0)

# Tavily web search API
TAVILY_KEY = os.getenv("TAVILY_KEY")

SERPER_API_KEY = os.getenv("SERPER_API_KEY")

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL")
AI_KEY = os.getenv("AI_KEY")
AI_BASE_URL = os.getenv("AI_BASE_URL")

# ---- 视觉 / 视频分析：各自独立 base_url、model、key，缺省回退 AI_KEY / AI_BASE_URL ----
VISION_MODEL = os.getenv("VISION_MODEL")
VISION_BASE_URL = os.getenv("VISION_BASE_URL") or AI_BASE_URL
VISION_API_KEY = (os.getenv("VISION_API_KEY") or AI_KEY or "").strip()

VIDEO_VISION_MODEL = os.getenv("VIDEO_VISION_MODEL")
VIDEO_VISION_BASE_URL = os.getenv("VIDEO_VISION_BASE_URL") or AI_BASE_URL
VIDEO_VISION_API_KEY = (os.getenv("VIDEO_VISION_API_KEY") or AI_KEY or "").strip()

# ---- 对话压缩专用模型：独立 base_url 与 model，api key 缺省回退 AI_KEY ----
COMPRESSION_MODEL = os.getenv("COMPRESSION_MODEL") or DEFAULT_MODEL
COMPRESSION_BASE_URL = os.getenv("COMPRESSION_BASE_URL") or AI_BASE_URL
COMPRESSION_API_KEY = (os.getenv("COMPRESSION_API_KEY") or AI_KEY or "").strip()

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_API_MODEL = os.getenv("DASHSCOPE_API_MODEL")

# NapCat send_group_ai_record voice character id (override via AI_VOICE_CHARACTER)
AI_VOICE_CHARACTER = (os.getenv("AI_VOICE_CHARACTER") or "lucy-voice-female1").strip()

# ---- 火山引擎流式 TTS（src/tts/），三要素从环境变量加载 ----
TTS_APP_ID = (os.getenv("TTS_APP_ID") or "").strip()
TTS_ACCESS_TOKEN = (os.getenv("TTS_ACCESS_TOKEN") or "").strip()
TTS_VOICE_TYPE = (os.getenv("TTS_VOICE_TYPE") or "").strip()

# ---- Breeze Blue TTS（src/tts/breeze.py，qq_send_group_msg_voice_breeze 使用）----
BREEZE_API_KEY = (os.getenv("BREEZE_API_KEY") or "").strip()
BREEZE_VOICE_ID = (os.getenv("BREEZE_VOICE_ID") or "voc_zsfm5n3f4uyn").strip()
BREEZE_BASE_URL = (
    os.getenv("BREEZE_BASE_URL") or "https://api.breeze.blue"
).strip().rstrip("/")
# 可选：不填时默认 breeze-tts-2，文本带音频标签时自动切 breeze-tts-2-multilingual
BREEZE_TTS_MODEL = (os.getenv("BREEZE_TTS_MODEL") or "").strip()
BREEZE_LANGUAGE_CODE = (os.getenv("BREEZE_LANGUAGE_CODE") or "zh").strip()

# ---- 生图平台切换（aliyun / volc），key 与模型读环境变量 ----
IMAGE_GEN_PLATFORM = (os.getenv("IMAGE_GEN_PLATFORM") or "aliyun").strip().lower()
ARK_API_KEY = (os.getenv("ARK_API_KEY") or "").strip()
VOLCES_IMAGE_MODEL = (
    os.getenv("VOLCES_IMAGE_MODEL") or "doubao-seedream-5-0-260128"
).strip()

# ---- MusicAPI（Suno 风格）persona 音乐生成 ----
# MUSIC_API_KEY: MusicAPI bearer token；MUSIC_API_PERSONA_ID: 虚拟歌手 persona_id
MUSIC_API_KEY = (os.getenv("MUSIC_API_KEY") or "").strip()
MUSIC_API_PERSONA_ID = (os.getenv("MUSIC_API_PERSONA_ID") or "").strip()
MUSIC_API_BASE_URL = (
    os.getenv("MUSIC_API_BASE_URL") or "https://api.musicapi.ai"
).strip().rstrip("/")

# 深度音频开放平台：高清点歌台、改词翻唱 v2、RVC 共用企业 Token
DEEPVOICEFIX_TOKEN = (os.getenv("DEEPVOICEFIX_TOKEN") or "").strip()

# ---- Arpeggi AI 翻唱（声线转换 + 音轨分离）----
ARPEGGI_API_KEY = (os.getenv("ARPEGGI_API_KEY") or "").strip()
ARPEGGI_VOICE_MODEL_ID = (os.getenv("ARPEGGI_VOICE_MODEL_ID") or "").strip()
ARPEGGI_BASE_URL = (
    os.getenv("ARPEGGI_BASE_URL") or "https://arpeggi.io/api/kits/v1"
).strip().rstrip("/")

# QQ 音乐直链接口可选 Cookie（部分歌曲需要登录态才返回 vkey）
QQ_MUSIC_COOKIE = (os.getenv("QQ_MUSIC_COOKIE") or "").strip()


# ---- 梗识别（src/meme/）：embedding 走 DashScope OpenAI 兼容接口，复用 DASHSCOPE_API_KEY ----
MEME_EMBEDDING_BASE_URL = (
    os.getenv("MEME_EMBEDDING_BASE_URL")
    or "https://dashscope.aliyuncs.com/compatible-mode/v1"
).strip().rstrip("/")
MEME_EMBEDDING_MODEL = (
    os.getenv("MEME_EMBEDDING_MODEL") or "qwen3.7-text-embedding-flash"
).strip()


def _env_number(name: str, default, cast):
    try:
        value = cast(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if math.isfinite(value) else default


MEME_EMBEDDING_DIM = int(_env_number("MEME_EMBEDDING_DIM", 1024, int))
# 语义兜底命中阈值（余弦相似度）
MEME_SEMANTIC_THRESHOLD = float(_env_number("MEME_SEMANTIC_THRESHOLD", 0.62, float))
# 自动学习群内新梗/黑话：每日批量提取与联网查证的次数上限
MEME_LEARN_ENABLED = (os.getenv("MEME_LEARN_ENABLED") or "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
MEME_EXTRACT_DAILY = int(_env_number("MEME_EXTRACT_DAILY", 200, int))
MEME_VERIFY_DAILY = int(_env_number("MEME_VERIFY_DAILY", 20, int))
# 热榜补充新梗：每天最多查证的热榜词数；<=0 关闭
MEME_HOT_DAILY = int(_env_number("MEME_HOT_DAILY", 10, int))
# 每隔多少次 @ 回复提供一次“可选化用”的梗；<=0 关闭
MEME_SUGGEST_EVERY = int(_env_number("MEME_SUGGEST_EVERY", 4, int))


# ---- 定时说说（src/qzone/）：每天 N 条（1～3），在活跃时段内随机时间发布 ----
QZONE_AUTO_ENABLED = (os.getenv("QZONE_AUTO_ENABLED") or "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
QZONE_AUTO_DAILY = min(max(int(_env_number("QZONE_AUTO_DAILY", 1, int)), 1), 3)
# 活跃时段（本地时间，分钟精度），以及两条之间的最小间隔（小时）
QZONE_AUTO_START = (os.getenv("QZONE_AUTO_START") or "09:00").strip()
QZONE_AUTO_END = (os.getenv("QZONE_AUTO_END") or "23:30").strip()
QZONE_AUTO_MIN_GAP_HOURS = float(_env_number("QZONE_AUTO_MIN_GAP_HOURS", 3, float))


def _parse_int_list(raw: str) -> list[int]:
    ids: list[int] = []
    for part in raw.replace(";", ",").split(","):
        _p = part.strip()
        if not _p:
            continue
        try:
            ids.append(int(_p))
        except ValueError:
            pass
    return ids


# Comma- or semicolon-separated QQ group ids for scheduled proactive messages (08:00 / 19:00 local)
PROACTIVE_GROUP_IDS: list[int] = _parse_int_list((os.getenv("PROACTIVE_GROUP_IDS") or "").strip())

# 管理员 QQ 账号（逗号或分号分隔），可执行 /shutdown、/startup 等管理员指令
ADMIN_QQ_IDS: list[int] = _parse_int_list((os.getenv("ADMIN_QQ_IDS") or "").strip())

# 群聊黑名单（逗号或分号分隔的群号），进入黑名单的群任何消息都不处理
GROUP_BLACKLIST: set[int] = set(_parse_int_list((os.getenv("GROUP_BLACKLIST") or "").strip()))

# 账号黑名单（逗号或分号分隔的 QQ 号），这些账号不会触发 @ 回复与随机插话
ACCOUNT_BLACKLIST: set[int] = set(_parse_int_list((os.getenv("ACCOUNT_BLACKLIST") or "").strip()))


def _parse_ws_cmd_tcp_bind(s: str) -> tuple[str, int] | None:
    s = s.strip()
    if not s or ":" not in s:
        return None
    host, _, port_s = s.rpartition(":")
    host = host.strip() or "127.0.0.1"
    try:
        port = int(port_s.strip())
    except ValueError:
        return None
    if not (1 <= port <= 65535):
        return None
    return host, port


# 可选：host:port，本地 TCP 每连接读一行 JSON 后经当前 NapCat WS 发送（便于脚本 echo | nc）
_ws_cmd_tcp_raw = (os.getenv("WS_CMD_TCP") or "").strip()
WS_CMD_TCP_ADDR: tuple[str, int] | None = _parse_ws_cmd_tcp_bind(_ws_cmd_tcp_raw)

# 无 TTY / 服务进程时可设为 0：关闭从 stdin 读行发送
WS_STDIN_CMD = (os.getenv("WS_STDIN_CMD") or "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


# 有表演指令时的 guidance_scale（官方建议情绪化台词 1～3）与音量倍率（0.01～2）
BREEZE_GUIDANCE_SCALE = min(max(_env_number("BREEZE_GUIDANCE_SCALE", 2.0, float), 1.0), 10.0)
BREEZE_VOLUME = min(max(_env_number("BREEZE_VOLUME", 1.0, float), 0.01), 2.0)


# ---- 语音轮次：每个群的 @ 回复每隔随机 N 轮（MIN～MAX）必来一次语音 ----
# 该轮把 qq_send_group_msg 换成 qq_send_group_msg_voice_breeze；MAX<=0 关闭
VOICE_TURN_MIN = max(int(_env_number("VOICE_TURN_MIN", 5, int)), 1)
VOICE_TURN_MAX = int(_env_number("VOICE_TURN_MAX", 10, int))
if 0 < VOICE_TURN_MAX < VOICE_TURN_MIN:
    VOICE_TURN_MAX = VOICE_TURN_MIN
