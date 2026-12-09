"""Decode saved standard USB descriptors. No USB I/O."""


def total_length(header, kind):
    minimum = {2: 9, 15: 5}[kind]
    if not header or len(header) < minimum or header[0] != minimum or header[1] != kind:
        raise ValueError(f'invalid header for descriptor type {kind}')
    total = int.from_bytes(header[2:4], 'little')
    if total < minimum:
        raise ValueError(f'invalid total length {total}')
    return total


def describe_block(data, kind):
    if total_length(data, kind) != len(data):
        raise ValueError('descriptor block length mismatch')
    offset = 0
    lines = []
    while offset < len(data):
        if len(data) - offset < 2:
            raise ValueError(f'incomplete descriptor header at {offset}')
        size, tag = data[offset:offset + 2]
        if size < {2: 9, 4: 9, 5: 7, 11: 8, 15: 5, 16: 3}.get(tag, 2) or size > len(data) - offset:
            raise ValueError(f'invalid length {size} at {offset}')
        part = data[offset:offset + size]
        if tag == 4:
            lines.append(f'  IF {part[2]} alt {part[3]} eps {part[4]} class {part[5]:02x}/{part[6]:02x}/{part[7]:02x} iIf {part[8]}')
        elif tag == 5:
            lines.append(f'    EP {part[2]:02x} attr {part[3]:02x} maxpkt {int.from_bytes(part[4:6], "little")} interval {part[6]}')
        elif tag == 11:
            lines.append(f'  IAD first {part[2]} count {part[3]} class {part[4]:02x}/{part[5]:02x}/{part[6]:02x} iFunc {part[7]}')
        elif tag == 16:
            lines.append(f'  cap type {part[2]:#x} len {size} {part.hex()}')
        elif tag != 15:
            lines.append(f'  desc type {tag:#x} len {size} {part.hex()}')
        offset += size
    return lines
