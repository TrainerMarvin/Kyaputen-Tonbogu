from __future__ import annotations

import httpx


class OneBotSender:
    def __init__(self, base_url: str, access_token: str, timeout: float = 10.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._access_token = access_token
        self._timeout = timeout

    async def send_group_message(self, group_id: int, message: str) -> None:
        headers = {}
        if self._access_token:
            headers["Authorization"] = f"Bearer {self._access_token}"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/send_group_msg",
                json={"group_id": group_id, "message": message},
                headers=headers,
            )
            response.raise_for_status()
