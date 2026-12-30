"""FeiHou Easy MAGI-2 · RunningHub 版。类名、连线类型和界面标识都与标准版不同，两个版本可以同时安装。"""

import os as _os

if _os.name == "nt":
    # 部分 Windows 环境里 aiohttp 的 sendfile 会卡住，素材缩略图加载不出来（同 Easy H3 的处理）。
    try:
        import aiohttp.web_fileresponse as _fileresponse

        _fileresponse.NOSENDFILE = True
    except Exception:
        pass

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
