"""高清点歌台选歌、改词翻唱 v2 和固定音色 RVC。仅接受曲库音源。"""

import asyncio
import re
import unicodedata
from typing import Literal
from uuid import uuid4

import httpx

import config

_KARAOKE = "/a/open/karaoke/v2"
_LYRIC = "/a/open/coverLyric/v2"
_RVC_CREATE = "https://wechatscan.com/a/open/karaoke/cover"
_RVC_ORDER = "/a/open/karaoke/order"

SingerGender = Literal["MALE", "FEMALE"]
# 目标模型固定为女声。男声升整八度，保留与原伴奏的调性关系。
_RVC_TUNE = {"MALE": 12, "FEMALE": 0}


class MusicError(RuntimeError):
    """可向群聊展示的错误，不包含请求体、Token 或音源地址。"""


class UncertainResponse(MusicError):
    """请求可能已经生效；付费接口不可直接重试。"""


def client(*, transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    if not config.DEEPVOICEFIX_TOKEN:
        raise MusicError("未配置 DEEPVOICEFIX_TOKEN。")
    return httpx.AsyncClient(
        transport=transport,
        base_url="https://www.wechatscan.com",
        headers={
            "token": config.DEEPVOICEFIX_TOKEN,
            "Content-Type": "application/json;charset=UTF-8",
        },
        timeout=httpx.Timeout(30, connect=10),
    )


def _reason(value: object) -> str:
    text = str(value or "平台未说明原因")
    if config.DEEPVOICEFIX_TOKEN:
        text = text.replace(config.DEEPVOICEFIX_TOKEN, "***")
    return re.sub(r"https?://\S+", "[链接]", text, flags=re.IGNORECASE)[:120]


async def _request(
    api: httpx.AsyncClient,
    path: str,
    payload: dict,
    *,
    get: bool = False,
    timeout: int = 30,
) -> dict:
    try:
        if get:
            response = await api.get(path, params=payload)
        else:
            response = await api.post(
                path, json=payload, timeout=httpx.Timeout(timeout, connect=10)
            )
        response.raise_for_status()
        body = response.json()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {400, 401, 403, 404}:
            raise MusicError(
                f"音乐平台拒绝请求（HTTP {exc.response.status_code}）。"
            ) from None
        raise UncertainResponse(f"音乐平台 HTTP {exc.response.status_code}。") from None
    except (httpx.HTTPError, ValueError):
        raise UncertainResponse("音乐平台请求超时、连接失败或响应异常。") from None
    if not isinstance(body, dict) or not isinstance(body.get("code"), int):
        raise UncertainResponse("音乐平台响应格式异常。")
    code = body["code"]
    if code != 200:
        reason = {
            401: "企业 Token 无效",
            6022: "翻唱余额不足",
            6023: "音源下载失败或已过期",
            6024: "没有可用的音色模型",
            6025: "音色模型尚未生效",
            720018: "无法识别原唱歌词，请补充歌词",
            760113: "未找到企业团队",
        }.get(code, _reason(body.get("msg")))
        raise MusicError(f"音乐平台错误 {code}：{reason}")
    data = body.get("data")
    if data is None and path == _RVC_CREATE:  # 配置回调时可只有 code、msg
        return {}
    if not isinstance(data, dict):
        raise UncertainResponse("音乐平台未返回有效数据。")
    return data


def _key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


async def search(api: httpx.AsyncClient, keyword: str) -> list[dict]:
    if not keyword.strip():
        raise MusicError("请提供歌名或歌手。")
    data = await _request(api, f"{_KARAOKE}/search", {"keyword": keyword.strip()})
    songs = data.get("list")
    if not isinstance(songs, list):
        raise MusicError("点歌台未返回歌曲列表。")
    return [
        s
        for s in songs
        if isinstance(s, dict)
        and s.get("name")
        and all(
            isinstance(s.get(k) or "", str) for k in ("name", "singer", "albumName")
        )
    ]


async def select(
    api: httpx.AsyncClient, title: str, singer: str = "", album: str = ""
) -> dict:
    song, _ = await select_with_results(api, title, singer, album)
    return song


async def select_with_results(
    api: httpx.AsyncClient, title: str, singer: str = "", album: str = ""
) -> tuple[dict, list[dict]]:
    """保留完整 song 给 resolve，不把有时效的 mediaId 交给模型拼装。"""
    title = title.strip().removeprefix("《").removesuffix("》").strip()
    singer, album = singer.strip(), album.strip()
    if not title or "://" in title or len(title) > 255 or len(singer) > 255:
        raise MusicError("请提供确定的歌名，歌名和歌手各不超过 255 字。")
    songs = await search(api, f"{title} {singer}".strip())
    matches = [
        s
        for s in songs
        if _key(s["name"]) == _key(title)
        and (not singer or _key(s.get("singer") or "") == _key(singer))
        and (not album or _key(s.get("albumName") or "") == _key(album))
    ]
    if not matches:
        raise MusicError("没有完全匹配的歌曲，请用 search_music 核对歌名、歌手和版本。")
    singers = {_key(s.get("singer") or "") for s in matches}
    if len(singers) > 1:
        options = "、".join(dict.fromkeys(s.get("singer") or "未知" for s in matches))
        raise MusicError(f"同名歌曲有多个歌手（{options[:160]}），请先确认歌手。")
    return matches[0], songs


def _cover_title(name: str) -> str:
    """只剥离常见版本后缀，不用歌名子串匹配其他作品。"""
    return re.sub(
        r"\s*(?:\((?:女声版?|女生版?|翻唱[^()]*|cover[^()]*|live|现场版)\)"
        r"|[- ]\s*(?:女声版|女生版|翻唱版))$",
        "",
        _key(name),
    ).strip()


async def cover_candidates(
    api: httpx.AsyncClient, song: dict, initial: list[dict]
) -> list[dict]:
    """保留首次命中顺序，再按歌名补查被原唱关键词排除的版本。"""
    title = _cover_title(song["name"])
    if not title:
        return []
    try:
        extra = await search(api, title)
    except MusicError:
        extra = []  # 补查失败不影响首次查询中已经拿到的音源
    original = _key(song.get("singer") or "")
    candidates = []
    seen = set()
    for item in [*initial, *extra]:
        singer = _key(item.get("singer") or "")
        if not singer or singer == original or _cover_title(item["name"]) != title:
            continue
        key = (singer, _key(item["name"]), _key(item.get("albumName") or ""))
        if key not in seen:
            candidates.append(item)
            seen.add(key)
    return candidates


def _audio_url(value: object) -> str:
    if isinstance(value, str) and value.startswith(("https://", "http://")):
        try:
            if httpx.URL(value).host:
                return value
        except httpx.InvalidURL:
            pass
    raise MusicError("未获取到有效音频链接，请核对歌曲版本或订单状态。")


async def resolve(
    api: httpx.AsyncClient, song: dict, *, need_lyrics: bool
) -> tuple[str, str]:
    data = await _request(api, f"{_KARAOKE}/resolve", {"song": song}, timeout=180)
    for field, candidate in (("name", "candidateName"), ("singer", "candidateSinger")):
        if (
            data.get(candidate)
            and song.get(field)
            and _key(data[candidate]) != _key(song[field])
        ):
            raise MusicError("解析出的歌曲与所选版本不符，请重新选歌。")
    url = _audio_url(data.get("url"))
    lyrics = (data.get("correctLyric") or "").strip()
    if need_lyrics and not lyrics:
        try:
            extra = await _request(
                api,
                f"{_KARAOKE}/searchLyricByName",
                {"musicName": song["name"], "singer": song.get("singer") or ""},
                timeout=180,
            )
            lyrics = (extra.get("correctLyric") or "").strip()
        except MusicError:
            pass  # 补查失败仍可提供链接，手动改词也不强制要求原词
    return url, lyrics


async def _create_lyric_order(api: httpx.AsyncClient, payload: dict) -> str:
    state = uuid4().hex
    try:
        data = await _request(api, f"{_LYRIC}/create", {**payload, "state": state})
        order = data.get("order")
        if isinstance(order, dict) and order.get("orderUuid"):
            return order["orderUuid"]
    except UncertainResponse:
        pass
    # state 只用于核对，不是幂等键。创建结果不明确时绝不重发 create。
    try:
        data = await _request(api, f"{_LYRIC}/searchOrder", {"state": state}, get=True)
        matches = [
            o
            for o in data.get("list") or []
            if isinstance(o, dict) and o.get("state") == state
        ]
        if len(matches) == 1 and matches[0].get("orderUuid"):
            return matches[0]["orderUuid"]
    except MusicError:
        pass
    raise MusicError(f"改词订单受理情况不明，请先核对 state={state}，不要重复提交。")


async def _poll(api: httpx.AsyncClient, order_id: str, *, lyric: bool) -> str:
    delay = 5
    try:
        async with asyncio.timeout(1200):
            while True:
                await asyncio.sleep(delay)
                delay = min(delay + 1, 15)
                try:
                    if lyric:
                        data = await _request(
                            api, f"{_LYRIC}/detail", {"orderUuid": order_id}
                        )
                        order = data.get("order") or {}
                    else:
                        order = await _request(
                            api, _RVC_ORDER, {"orderId": order_id}, get=True
                        )
                except UncertainResponse:
                    continue  # 只重试查询，不重复下单
                if not isinstance(order, dict) or not order:
                    raise MusicError(f"未返回订单详情，请核对订单 {order_id}。")
                returned_id = order.get("orderUuid" if lyric else "orderId")
                if returned_id and returned_id != order_id:
                    raise MusicError(f"返回的订单号不符，请核对订单 {order_id}。")
                status = str(order.get("status") or "")
                if lyric:
                    stage = order.get("preparationStatus")
                    if (
                        "失败" in status
                        or status == "FAILED"
                        or str(stage).endswith("failed")
                    ):
                        raise MusicError(
                            f"改词失败：{_reason(order.get('failureRemark'))}"
                        )
                    if status == "已完成" and stage == "finished":
                        if order.get("billingStatus") == "FAILED":
                            raise MusicError(
                                f"改词结算失败，请核对订单 {order_id}，勿重提。"
                            )
                        return _audio_url(order.get("outputUrl"))
                elif status == "SUCCEEDED":
                    return _audio_url(order.get("coverUrl"))
                elif status == "FAILED":
                    raise MusicError(f"换声失败：{_reason(order.get('failureReason'))}")
    except TimeoutError:
        raise MusicError(f"等待超时，请核对订单 {order_id}，不要重复提交。") from None


async def cover(
    api: httpx.AsyncClient,
    song: dict,
    url: str,
    original: str,
    modified: str,
    *,
    singer_gender: SingerGender,
) -> str:
    if singer_gender not in _RVC_TUNE:
        raise MusicError("未确认原唱性别，未提交订单。")
    if modified:
        payload = {
            "sourceType": "karaoke",
            "sourceUrl": url,
            "musicName": song["name"],
            "modifiedLyricText": modified,
        }
        if original and len(original) <= 8000:
            payload["correctLyric"] = original
        lyric_id = await _create_lyric_order(api, payload)
        url = await _poll(api, lyric_id, lyric=True)

    # v2 无 modelUuid 字段，改词成功后仍需用 RVC 统一音色。
    order_id = uuid4().hex
    try:
        await _request(
            api,
            _RVC_CREATE,
            {
                "orderId": order_id,
                "userId": "MinkSona",
                "userGender": "FEMALE",
                "modelUuid": "2e7ca017b40c47fe9c5b35e1b83fb6ed",
                "coverMusicUrl": url,
                "coverMusicName": song["name"],
                "coverSingerName": song.get("singer") or "",
                "coverSingerGender": singer_gender,
                "tune": _RVC_TUNE[singer_gender],
            },
        )
    except UncertainResponse:
        pass  # RVC 使用本地生成的 orderId，可直接核对
    return await _poll(api, order_id, lyric=False)
