"""Check the installed distribution, including the license shipped to users."""
from importlib.metadata import distribution


def test_installed_license_matches_packaged_notice():
    package = distribution("numsim-cas")
    license_files = [
        path for path in package.files
        if path.name == "LICENSE" and ".dist-info/" in str(path)
    ]
    assert license_files, "The installed distribution must include its license"
    notice = license_files[0].read_text()
    assert "GNU GENERAL PUBLIC LICENSE" in notice
    assert "Version 3, 29 June 2007" in notice
    assert package.metadata["License"].split() == notice.split()
