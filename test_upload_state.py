import pytest

from upload_state import safe_upload_suffix, uploaded_file_signature, uploaded_files_signature


class Upload:
    def __init__(self, name, content):
        self.name = name
        self._content = content

    def getvalue(self):
        return self._content


def test_upload_signature_tracks_filename_and_content():
    original = Upload("scan.png", b"first")
    assert uploaded_file_signature(original) == uploaded_file_signature(Upload("scan.png", b"first"))
    assert uploaded_file_signature(original) != uploaded_file_signature(Upload("scan.png", b"second"))
    assert uploaded_file_signature(original) != uploaded_file_signature(Upload("other.png", b"first"))


def test_uploads_signature_preserves_order_and_empty_state():
    first = Upload("first.png", b"1")
    second = Upload("second.png", b"2")
    assert uploaded_files_signature(None) == ()
    assert uploaded_files_signature([first, second]) != uploaded_files_signature([second, first])


def test_safe_upload_suffix_ignores_untrusted_path_components():
    assert safe_upload_suffix("../../outside/image.PNG", {".png", ".jpg"}) == ".png"
    assert safe_upload_suffix(r"..\\..\\outside\\image.jpg", {".png", ".jpg"}) == ".jpg"


def test_safe_upload_suffix_rejects_unapproved_extension():
    with pytest.raises(ValueError, match="unsupported"):
        safe_upload_suffix("../../outside/model.onnx.exe", {".onnx"})
