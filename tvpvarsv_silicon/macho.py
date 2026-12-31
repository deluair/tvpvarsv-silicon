"""Apple Silicon 64-bit Mach-O executable emitter with ad-hoc codesign (-s -).

Writes a minimal, valid macOS ARM64 Mach-O executable directly from raw machine
code and read-only constant bytes — requiring no C compiler, assembler, or linker.
"""

from __future__ import annotations

import stat
import struct
import subprocess
from pathlib import Path

PAGE_SIZE = 0x4000  # 16 KiB Apple Silicon page size
VM_BASE = 0x100000000
CODE_OFFSET = 0x1000  # 4 KiB offset inside __TEXT leaves generous room for load commands


def _pad8(data: bytes) -> bytes:
    rem = len(data) % 8
    return data if rem == 0 else data + b"\x00" * (8 - rem)


def _align_page(n: int) -> int:
    return ((n + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE


def emit_macho_arm64(
    code_bytes: bytes,
    rodata_bytes: bytes,
    output_path: str | Path,
    sign: bool = True,
) -> Path:
    """Emit a standalone Apple Silicon ARM64 Mach-O executable and optionally codesign it."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    text_end = CODE_OFFSET + len(code_bytes) + len(rodata_bytes)
    text_seg_size = _align_page(text_end)
    linkedit_off = text_seg_size

    lcs: list[bytes] = []

    # 1. LC_SEGMENT_64 __PAGEZERO
    lcs.append(
        struct.pack(
            "<II16sQQQQIIII",
            0x19,  # LC_SEGMENT_64
            72,
            b"__PAGEZERO".ljust(16, b"\x00"),
            0,
            VM_BASE,
            0,
            0,
            0,
            0,
            0,
            0,
        )
    )

    # 2. LC_SEGMENT_64 __TEXT with __text and __const sections
    ro_off = CODE_OFFSET + len(code_bytes)
    sections = [
        struct.pack(
            "<16s16sQQIIIIIIII",
            b"__text".ljust(16, b"\x00"),
            b"__TEXT".ljust(16, b"\x00"),
            VM_BASE + CODE_OFFSET,
            len(code_bytes),
            CODE_OFFSET,
            2,  # 4-byte align
            0,
            0,
            0x80000400,  # S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
            0,
            0,
            0,
        )
    ]
    if len(rodata_bytes) > 0:
        sections.append(
            struct.pack(
                "<16s16sQQIIIIIIII",
                b"__const".ljust(16, b"\x00"),
                b"__TEXT".ljust(16, b"\x00"),
                VM_BASE + ro_off,
                len(rodata_bytes),
                ro_off,
                3,  # 8-byte align
                0,
                0,
                0x0,
                0,
                0,
                0,
            )
        )
    sect_blob = b"".join(sections)
    lcs.append(
        struct.pack(
            "<II16sQQQQIIII",
            0x19,
            72 + len(sect_blob),
            b"__TEXT".ljust(16, b"\x00"),
            VM_BASE,
            text_seg_size,
            0,
            text_seg_size,
            5,  # VM_PROT_READ | VM_PROT_EXECUTE
            5,
            len(sections),
            0,
        )
        + sect_blob
    )

    # 3. LC_SEGMENT_64 __LINKEDIT (codesign appends LC_CODE_SIGNATURE here)
    lcs.append(
        struct.pack(
            "<II16sQQQQIIII",
            0x19,
            72,
            b"__LINKEDIT".ljust(16, b"\x00"),
            VM_BASE + text_seg_size,
            PAGE_SIZE,
            linkedit_off,
            0,
            1,  # VM_PROT_READ
            1,
            0,
            0,
        )
    )

    # 4. LC_LOAD_DYLINKER /usr/lib/dyld
    dyld_path = _pad8(b"/usr/lib/dyld\x00")
    lcs.append(struct.pack("<III", 0x0E, 12 + len(dyld_path), 12) + dyld_path)

    # 5. LC_BUILD_VERSION (PLATFORM_MACOS = 1, minos 14.0.0, sdk 14.0.0)
    lcs.append(struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0))

    # 6. LC_MAIN (entryoff = CODE_OFFSET, stacksize = 0 -> default 8 MiB)
    lcs.append(struct.pack("<IIQQ", 0x80000028, 24, CODE_OFFSET, 0))

    # 7. LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib (required by macOS dyld kernel loader; zero symbols called)
    lib_path = _pad8(b"/usr/lib/libSystem.B.dylib\x00")
    lcs.append(
        struct.pack("<IIIIII", 0x0C, 24 + len(lib_path), 24, 2, 0x054C0000, 0x00010000)
        + lib_path
    )

    # 8. LC_SYMTAB & LC_DYSYMTAB (empty)
    lcs.append(struct.pack("<IIIIII", 0x02, 24, 0, 0, linkedit_off, 0))
    lcs.append(struct.pack("<IIIIIIIIIIIIIIIIIIII", 0x0B, 80, *([0] * 18)))

    lc_blob = b"".join(lcs)
    header = struct.pack(
        "<IIIIIIII",
        0xFEEDFACF,  # MH_MAGIC_64
        0x0100000C,  # CPU_TYPE_ARM64
        0,           # CPU_SUBTYPE_ARM64_ALL
        2,           # MH_EXECUTE
        len(lcs),
        len(lc_blob),
        0x00200085,  # MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
        0,
    )

    if len(header) + len(lc_blob) > CODE_OFFSET:
        raise ValueError("Mach-O load commands exceed CODE_OFFSET")

    buf = bytearray(text_seg_size)
    buf[0 : len(header)] = header
    buf[len(header) : len(header) + len(lc_blob)] = lc_blob
    buf[CODE_OFFSET : CODE_OFFSET + len(code_bytes)] = code_bytes
    if rodata_bytes:
        buf[ro_off : ro_off + len(rodata_bytes)] = rodata_bytes

    out.write_bytes(buf)
    out.chmod(out.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    if sign:
        subprocess.run(["codesign", "-s", "-", "-f", str(out)], check=True, capture_output=True)

    return out
