"""Извлечение серии s21(H) из RAR5 при помощи системной библиотеки libarchive."""

import ctypes
from ctypes.util import find_library
from pathlib import Path
import re


def extract_rar(source, destination):
    """Распаковать измерительные pickle-файлы в переданный каталог."""
    library = find_library("archive")
    if library is None:
        raise RuntimeError("Нужна libarchive. Можно также передать каталог уже распакованных измерений.")
    api = ctypes.CDLL(library)
    ptr, string, integer = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int

    def bind(name, result, *arguments):
        function = getattr(api, name)
        function.restype = result
        function.argtypes = arguments
        return function

    create = bind("archive_read_new", ptr)
    enable = bind("archive_read_support_format_rar5", integer, ptr)
    open_file = bind("archive_read_open_filename", integer, ptr, string, ctypes.c_size_t)
    next_entry = bind("archive_read_next_header", integer, ptr, ctypes.POINTER(ptr))
    entry_name = bind("archive_entry_pathname", string, ptr)
    read_data = bind("archive_read_data", ctypes.c_ssize_t, ptr, ptr, ctypes.c_size_t)
    error_string = bind("archive_error_string", string, ptr)
    free = bind("archive_read_free", integer, ptr)
    archive = create()

    def check(code):
        if code < 0:
            raise RuntimeError(error_string(archive).decode(errors="replace"))

    try:
        check(enable(archive))
        check(open_file(archive, bytes(source), 10240))
        buffer = ctypes.create_string_buffer(1 << 20)
        entry = ptr()
        while (status := next_entry(archive, ctypes.byref(entry))) != 1:
            check(status)
            name = entry_name(entry).decode()
            if not re.fullmatch(r"s21\(H\)_\d+\.\d+K\.pickle", name):
                raise ValueError(f"Неожиданная запись в архиве {name!r}")
            with (Path(destination) / name).open("wb") as stream:
                while (amount := read_data(archive, buffer, len(buffer))) != 0:
                    check(amount)
                    stream.write(buffer.raw[:amount])
    finally:
        free(archive)
