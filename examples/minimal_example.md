# 最小调用示例

> 本文件为接口示意，示意输出取自开发期对公开论文的测试运行，仅说明输入/输出形态，**不是平台正式案例的测评结果**。

## 输入

任意科研 PDF，例如一篇双栏论文 `paper.pdf`（数字版或扫描版均可，解析器自动检测文字层并在无文字层时回退 OCR）。

## 调用

```bash
python -m pip install -r requirements.txt
python src/pdf_parser.py paper.pdf > result.json
```

Agent 以技能方式调用时，入口相同：`src/pdf_parser.py` 接收一个 PDF 路径，向 stdout 输出单个 JSON 文档；退出码 0 表示解析完成（含降级完成），非 0 表示文件不可读或加密。

## 示意输出（节选，示例）

```json
{
  "meta": {
    "source": "paper.pdf",
    "parser": "scientific-pdf-parser/5.0",
    "pages": 15,
    "title": "Performance benchmarking of microbubble-localization algorithms ...",
    "doi": "https://doi.org/10.1038/s41551-021-00824-8",
    "abstract": "Ultrafast ultrasound localization microscopy can be used to ..."
  },
  "layout": { "page_1": { "columns": [[42.5, 291.6], [303.6, 552.8]], "n_columns": 2 } },
  "blocks": [
    { "id": "p1_b4", "type": "body", "page": 1, "column": "left",
      "bbox": [42.5, 367.1, 291.6, 388.9],
      "text": "The circulatory system carries essential nutrients ...",
      "drop_cap": { "char": "T", "size": 41.6 } }
  ],
  "sections": [ { "id": "p2_b1", "title": "results", "page": 2, "level": 2 } ],
  "tables": [ { "id": "table_p8_1", "page": 8, "n_rows": 20, "n_cols": 27,
                "verified_by_caption": true, "bbox": [42, 90, 553, 700] } ],
  "formula_refs": { "defined": { "1": { "page": 11, "top": 120.3 } },
                    "undefined_references": [], "external_references": [] },
  "references": [ { "page": 11, "text": "1. Tanter, M. and Fink, M. ..." } ],
  "headers_footers": [ { "page": 2, "kind": "header", "text": "Nature Biomedical Engineering" } ],
  "warnings": []
}
```

## 输出字段要点

- `blocks[].bbox` / `page`：每个文本块指回原文页码与坐标，支撑「核得回」；
- `layout`：每页栏带划分，阅读顺序按左栏→右栏输出，支撑「排得对」；
- `sections` / `tables` / `formula_refs` / `references`：章节、表格、公式编号台账、参考文献的结构化结果，支撑「拆得清」；
- `warnings`：图片型表格、不可映射字形、OCR 低置信单元格等**如实标注**，不猜值补齐；
- `headers_footers`：剥离出的页眉页脚单独列出，不混入正文，支撑「提得全」。
