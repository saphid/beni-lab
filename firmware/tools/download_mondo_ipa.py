"""Download the owned Mondo iPhone app using an existing ipatool login."""

import argparse
import hashlib
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


BUNDLE = "com.mondorobotics.mondo.app"
VERSION = "1.0.105"
STORE_ID = "6788270471"
BUILD_ID = "894836873"


def verify(package):
    with zipfile.ZipFile(package) as archive:
        manifests = [entry for entry in archive.infolist()
                     if re.fullmatch(r"Payload/[^/]+\.app/Info\.plist", entry.filename)]
        if len(manifests) != 1 or manifests[0].file_size > 4 * 1024 * 1024:
            raise ValueError("Expected one main app Info.plist")
        info = plistlib.loads(archive.read(manifests[0]))
        if not isinstance(info, dict) or (info.get('CFBundleIdentifier'), info.get('CFBundleShortVersionString')) != (BUNDLE, VERSION):
            raise ValueError("Unexpected app or version; not saving the download")
        executable = info.get('CFBundleExecutable')
        if not isinstance(executable, str) or not re.fullmatch(r'[^/]+', executable) or executable in ('.', '..'):
            raise ValueError("Invalid main executable name")
        member = manifests[0].filename.rsplit('/', 1)[0] + '/' + executable
        if member not in archive.namelist() or not archive.getinfo(member).file_size:
            raise ValueError("Package is missing its app executable")
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError("IPA failed ZIP integrity check")
    digest = hashlib.sha256()
    with package.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'One-time setup on Mac: brew install ipatool; then run ipatool auth login '
        '--email YOUR_APPLE_ACCOUNT in your terminal. Enter secrets only at its prompts.'))
    parser.add_argument('--output', type=Path,
                        default=Path.home() / 'Desktop' / f'Mondo-{VERSION}.ipa')
    parser.add_argument('--verify-only', type=Path, metavar='IPA',
                        help='check a local IPA without contacting Apple')
    args = parser.parse_args()
    if args.verify_only:
        print(f'{BUNDLE} {VERSION}  SHA-256: {verify(args.verify_only.expanduser())}')
        return
    target = args.output.expanduser().absolute()
    if os.path.lexists(target):
        raise ValueError(f'Not overwriting {target}; inspect it with --verify-only')
    tool = shutil.which('ipatool')
    if not tool:
        raise ValueError('ipatool not found. On Mac: brew install ipatool (see --help).')
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.mondo-ipa-') as folder:
        package = Path(folder) / 'download.ipa'
        result = subprocess.run([tool, 'download', '--app-id', STORE_ID,
                                 '--external-version-id', BUILD_ID, '--output', str(package)])
        if result.returncode:
            raise ValueError('App Store download failed; no IPA published. Check ipatool sign-in and app ownership. If Apple returned 503, retry later.')
        digest = verify(package)
        package.chmod(0o600)
        os.link(package, target)
        print(f'{target}\n{BUNDLE} {VERSION}  SHA-256: {digest}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile, plistlib.InvalidFileException) as error:
        sys.exit(str(error))
