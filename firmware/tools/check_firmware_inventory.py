"""Check public metadata for the Beni V26.10.28.04 capture, not firmware bytes."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path


DATE = '2026-11-20'
DEFAULT_DIR = Path(__file__).resolve().parents[1] / 'evidence'
GROUPS = {
    '0200 0201 0202 023F': 'V26.09.12.77',
    '0300': 'V26.10.27.45', '0301': 'V26.10.27.45',
    '0500': 'V26.10.26.01', '0503': 'V26.10.26.99', '0504': 'V26.08.19.01',
    '0701 0711 0721 0731': 'V26.10.19.52', '0702 0712 0722 0732': 'V26.10.19.52',
    '0800': 'V25.12.01.01', '0A00': 'V00.00.00.19', '0000': 'V26.10.28.04',
}
X5 = 'gpt.conf data.json miniboot.img uboot.img vbmeta.img boot.img system.img hbre.img mondo.img ota_process'
A3_ROOT = 'LZ110_v26.10.27.45_26102819_RC_A3_NAND/'
A3 = '''flashall_spinand_over_x5.bat images/ images/preboot.itb images/boot.itb
images/lpddr_fw/ images/lpddr_fw/lpddr5_fw.bin images/preboot_sign.itb images/spl/
images/spl/spl_im_signed_nand.img.pro.enc images/spl/spl_im_burn_signed_nand.img
images/spl/spl_im_burn_signed_nand.img.pro.enc images/u-boot/ images/u-boot/u-boot.bin
images/u-boot/uboot_env.img md-runtime-dependencies.txt README.MD flashall_spinand_over_x5.sh
dsp/ dsp/dsp_idram_sram_fw_0.bin SHA256SUMS package-info.conf'''
DONGLE_ROOT = 'LE20B01V07SIM7600G-M11_OTA_CUS_MDJQR/'
DONGLE = '''appsboot.mbn boot.img contents.xml ENPRG9x07.mbn NPRG9x07.mbn partition.mbn
partition_nand.xml recovery.img rpm.mbn sbl1.mbn system.img tz.mbn update.bin userdata.img'''


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coverage(label, actual, expected):
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    require(not missing and not extra,
            f'{label}: missing {sorted(missing)!r}; unexpected {sorted(extra)!r}')


def rows(directory, table, fields):
    path = directory / f'firmware-{table}-{DATE}.csv'
    with path.open(encoding='utf-8', newline='') as source:
        reader = csv.reader(source, strict=True)
        columns = fields.split()
        require(next(reader, None) == columns, f'{path.name}: wrong header')
        for values in reader:
            label = f'{path.name}:{reader.line_num}'
            require(len(values) == len(columns), f'{label}: wrong column count')
            row = dict(zip(columns, values))
            for field in ('bytes', 'compressed_bytes'):
                if field in row:
                    pattern = '0' if row.get('kind') == 'dir' else '[1-9][0-9]*'
                    require(re.fullmatch(pattern, row[field]), f'{label}: invalid {field}')
            directory_entry = row.get('kind') == 'dir'
            for field, pattern in [('crc32', '0{8}' if directory_entry else '[0-9a-f]{8}'),
                                   ('sha256', '' if directory_entry else '[0-9a-f]{64}')]:
                if field in row:
                    require(re.fullmatch(pattern, row[field]), f'{label}: invalid {field}')
            yield label, row


def check_members(directory):
    groups = {module: group for group in GROUPS for module in group.split()}
    seen = set()
    fingerprints = {}
    total = 0
    for label, row in rows(directory, 'members', 'filename module_id version bytes compressed_bytes zip_method crc32 sha256'):
        module = row['module_id']
        require(module in groups and module not in seen, f'{label}: unexpected or duplicate ID {module!r}')
        seen.add(module)
        group = groups[module]
        version = GROUPS[group]
        suffix = 'cfg' if module == '0000' else 'fw'
        filename = f'lz110_{module}_{version}_20261028.mass.{suffix}.plain.unsign'
        require(row['filename'] == filename and row['version'] == version, f'{label}: wrong filename/version')
        require(row['zip_method'] == '8', f'{label}: expected DEFLATE (8)')
        fingerprint = tuple(row[key] for key in ('sha256', 'crc32', 'bytes', 'compressed_bytes'))
        require(fingerprints.setdefault(group, fingerprint) == fingerprint, f'{label}: inconsistent repeated payload')
        total += int(row['bytes'])
    coverage('outer module IDs', seen, groups)
    require(len({value[0] for value in fingerprints.values()}) == len(GROUPS), 'outer: unexpected shared SHA-256')
    require(total == 1_038_551_347, 'outer: wrong total uncompressed length')


def check_children(directory, table, fields, expected):
    seen = set()
    for label, row in rows(directory, table, fields):
        key = row['parent_id'], row['entry_name']
        require(key not in seen, f'{label}: duplicate {key!r}')
        seen.add(key)
        if 'kind' in row:
            require(row['kind'] == ('dir' if key[1].endswith('/') else 'file'), f'{label}: wrong kind')
    coverage(table, seen, expected)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'census: duplicate JSON key {key!r}')
        result[key] = value
    return result


def check_census(directory):
    path = directory / f'firmware-volume-census-{DATE}.json'
    with path.open(encoding='utf-8') as source:
        census = json.load(source, object_pairs_hook=unique_object)
    entry_keys = ('-', 'd', 'l', 'ELF', 'script')
    expected = {
        'X5-hbre': ((277, 8, 171, 202, 1), {'183': 199, '94': 3}),
        'X5-mondo': ((1234, 207, 201, 313, 74), {'183': 311, '62': 2}),
        'X5-system': ((1837, 242, 610, 1008, 132), {'183': 1008}),
    }
    for profile in ('256', '512'):
        for name, counts in [('md', (70, 8, 0, 25, 23)), ('rootfs', (520, 117, 543, 149, 14)),
                             ('system', (1770, 273, 335, 857, 111)), ('userdata', (0, 0, 0, 0, 0))]:
            expected[f'A3-nand-{profile}-{name}'] = counts, {'183': counts[3]} if counts[3] else {}
    require(isinstance(census, dict), 'census: expected a JSON object')
    coverage('census volumes', census, expected)
    for volume, (counts, machines) in expected.items():
        record = census[volume]
        require(isinstance(record, dict), f'{volume}: expected a JSON object')
        coverage(volume, record, ('entries', 'elf_machine'))
        entries = {key: count for key, count in zip(entry_keys, counts) if count}
        for field, baseline in [('entries', entries), ('elf_machine', machines)]:
            actual = record[field]
            require(isinstance(actual, dict), f'{volume}.{field}: expected a JSON object')
            coverage(f'{volume}.{field}', actual, baseline)
            for key, value in actual.items():
                require(type(value) is int and value == baseline[key],
                        f'{volume}.{field}.{key}: expected integer {baseline[key]}, got {value!r}')


def check(directory):
    check_members(directory)
    a3_paths = {'', *A3.split()}
    for profile in ('256', '512'):
        for name in ('', 'system.ubi', 'rootfs.ubi', 'md.ubi', 'userdata.ubi', 'spinand-profile.conf'):
            a3_paths.add(f'images/nand-{profile}/{name}')
    nested = {('0300', name) for name in X5.split()} | {('0301', A3_ROOT + name) for name in a3_paths}
    check_children(directory, 'nested-zip-members', 'parent_id entry_name kind bytes crc32 sha256', nested)
    dongle = {('0800', DONGLE_ROOT + name) for name in DONGLE.split()}
    check_children(directory, 'dongle-members', 'parent_id entry_name bytes sha256', dongle)
    check_census(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-dir', type=Path, default=DEFAULT_DIR, help='directory containing the four dated public tables')
    try:
        check(parser.parse_args().evidence_dir)
    except (ValueError, csv.Error, OSError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    print('PASS: 20 outer members; 10 X5 files; 26 A3 files + 8 directories; 14 dongle files; 11 census volumes.')
    print('Public metadata only; no firmware bytes hashed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
