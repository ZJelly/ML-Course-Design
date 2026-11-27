"""Export the checked DOCX report through the installed WPS Writer."""

from pathlib import Path

import win32com.client


SOURCE = Path(__file__).parent / "028123088_张浩栋_可溯源RAG问答Agent_报告.docx"
TARGET = SOURCE.with_suffix(".pdf")


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    wps = win32com.client.DispatchEx("KWPS.Application")
    wps.Visible = False
    document = None
    try:
        document = wps.Documents.Open(str(SOURCE.resolve()), ReadOnly=True)
        document.ExportAsFixedFormat(str(TARGET.resolve()), 17)
    finally:
        if document is not None:
            document.Close(False)
        wps.Quit()
    print(TARGET)


if __name__ == "__main__":
    main()
