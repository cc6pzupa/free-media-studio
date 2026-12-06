"""Every packaging file carries the same version as app_entry.VERSION."""
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _version():
    return re.search(r"^VERSION='([^']+)'", (ROOT / 'app_entry.py').read_text(), re.M).group(1)


class VersionConsistency(unittest.TestCase):
    def test_packaging_versions_match(self):
        version = _version()
        expected = {
            'packaging/windows.iss': '#define AppVersion "%s"' % version,
            'packaging/linux_packages.py': "VERSION='%s'" % version,
            'packaging/cc-media-studio.spec': "'CFBundleShortVersionString':'%s'" % version,
            'android/app/build.gradle.kts': 'versionName = "%s"' % version,
            '.github/workflows/installers.yml': 'CC-Media-Studio-%s-android.apk' % version,
        }
        for path, text in expected.items():
            with self.subTest(path=path):
                self.assertIn(text, (ROOT / path).read_text())

    def test_android_version_code(self):
        major, minor, patch = (int(p) for p in _version().split('.')[:3])
        gradle = (ROOT / 'android/app/build.gradle.kts').read_text()
        self.assertIn('versionCode = %d' % (major * 10000 + minor * 100 + patch), gradle)


if __name__ == '__main__':
    unittest.main()
