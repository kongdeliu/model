import asyncio
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mineru.parser import MinerUApiParser
from mineru.parser.writer import FileBasedDataWriter

mcp = MCPServer(
    "mineru-pdf-parser",
    instructions="使用本地 MinerU API 服务解析 PDF，并返回 Markdown。",
)
parser = MinerUApiParser(
    api_url="http://127.0.0.1:8000",
    tier="standard",
    include_images=True,
)


def _parse_pdf(pdf_path: str, page_range: str | None, output_dir: str | None) -> str:
    path = Path(pdf_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"PDF 文件不存在：{path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"输入文件不是 PDF：{path}")

    options = {"page_range": page_range} if page_range else {}
    result = parser.parse(str(path), **options)
    if output_dir:
        result.save(FileBasedDataWriter(output_dir))
    return result.markdown()


@mcp.tool(
    name="parse_pdf",
    description="解析本地 PDF 文件并返回 Markdown；可指定页码范围（如 1-20）和结果保存目录。",
)
async def parse_pdf(
    pdf_path: str,
    page_range: str | None = None,
    output_dir: str | None = None,
) -> str:
    return await asyncio.to_thread(_parse_pdf, pdf_path, page_range, output_dir)


if __name__ == "__main__":
    mcp.run(transport="stdio")