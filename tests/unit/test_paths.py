from orvis.core.paths import KnownPaths

def test_resolve_alias():
    desktop = KnownPaths.resolve_alias("desktop")
    assert desktop is not None
    assert desktop.name.lower() == "desktop"

    documents = KnownPaths.resolve_alias("documents")
    assert documents is not None
    assert documents.name.lower() in ["documents", "my documents"]

    downloads = KnownPaths.resolve_alias("downloads")
    assert downloads is not None
    assert downloads.name.lower() == "downloads"

    assert KnownPaths.resolve_alias("unknown") is None
