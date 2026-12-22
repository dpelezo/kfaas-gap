import pytest

from kfaas_gaps.docs_folder import PART_WORDS, Page, load, match, split


def _page(path):
    return Page(path, path, ("text",))


def test_a_folder_is_read_with_titles_and_counts_of_what_was_left_out(tmp_path):
    (tmp_path / "guides").mkdir()
    (tmp_path / "guides" / "a.md").write_text("---\ntitle: 'Set up'\n---\n# Other\n\nbody")
    (tmp_path / "b.txt").write_text("no heading here")
    (tmp_path / "c.html").write_text(
        "<html><head><title>Page &amp; C</title><style>p{}</style></head>"
        "<body><p>Hello</p><p>there</p><script>bad()</script></body></html>"
    )
    (tmp_path / "logo.png").write_bytes(b"\x89PNG")
    (tmp_path / "latin.md").write_bytes("caf\xe9".encode("latin-1"))
    (tmp_path / "empty.md").write_text("  \n")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.md").write_text("# secret")
    pages, left_out = load(str(tmp_path))
    assert [(p.path, p.title) for p in pages] == [
        ("b.txt", "b"),
        ("c.html", "Page & C"),
        ("guides/a.md", "Set up"),
    ]
    assert pages[1].parts[0].split() == ["Hello", "there"]
    assert left_out == {"other file types": 1, "files that aren't UTF-8 text": 1, "empty files": 1}


def test_links_are_never_followed_out_of_the_folder(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.md").write_text("# private")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# a")
    (docs / "file.md").symlink_to(outside / "private.md")
    (docs / "folder").symlink_to(outside)
    pages, left_out = load(str(docs))
    assert [p.path for p in pages] == ["a.md"]
    assert left_out["links"] == 1


def test_a_missing_folder_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not a folder"):
        load(str(tmp_path / "none"))


def test_splitting_keeps_every_word_once_and_in_order():
    text = "# One\n" + "alpha " * 500 + "\n## Two\n" + "beta " * 1600 + "\nend"
    parts = split(text)
    assert " ".join(parts).split() == text.split()
    assert all(len(p.split()) <= PART_WORDS for p in parts)
    assert parts[1].startswith("## Two")  # cut at the heading


def test_part_ids_are_safe_in_a_prompt_and_unique():
    page = Page("my guide\n#2.md", "t", ("a", "b"))
    ids = page.part_ids()
    assert len(set(ids)) == 2
    assert not any(c.isspace() for i in ids for c in i)
    assert _page("a.md").part_ids() == ["a.md"]


@pytest.mark.parametrize(
    ("name", "path"),
    [
        ("guides/setup.md", "guides/setup.md"),
        ("https://help.example.com/guides/setup?x=1#top", "guides/setup.md"),
        ("https://help.example.com/docs/guides/setup/", "guides/setup.md"),
        ("/srv/app/docs/guides/setup.md", "guides/setup.md"),
        ("C:\\docs\\guides\\setup.md", "guides/setup.md"),
        ("https://help.example.com/my%20page", "my page.md"),
        ("https://help.example.com/guides/", "guides/index.md"),
    ],
)
def test_paths_and_urls_are_matched_to_pages(name, path):
    pages = [_page(path), _page("other.md")]
    matched, _ = match([(name, "id-1")], pages)
    assert matched == {(name, "id-1"): pages[0]}


def test_one_prefix_serves_the_whole_export_so_a_lookalike_isnt_guessed():
    pages = [_page("setup.md"), _page("a.md"), _page("b.md")]
    names = [("/docs/a.md",), ("/docs/b.md",), ("/blog/setup.md",)]
    matched, prefix = match(names, pages)
    assert prefix == "docs"
    assert set(matched) == {("/docs/a.md",), ("/docs/b.md",)}


def test_two_pages_with_one_name_are_ambiguous():
    matched, _ = match([("setup",)], [_page("setup.md"), _page("setup.html")])
    assert matched == {}


def test_the_id_is_used_when_the_path_fits_nothing():
    pages = [_page("a.md")]
    matched, _ = match([("s3-object-9", "a.md")], pages)
    assert matched == {("s3-object-9", "a.md"): pages[0]}


def test_equally_supported_prefixes_that_disagree_match_nothing():
    matched, _ = match([("/docs/a.md", "b.md")], [_page("a.md"), _page("b.md")])
    assert matched == {}
    nested = [_page("setup.md"), _page("guides/setup.md")]
    assert match([("/docs/guides/setup.md",)], nested)[0] == {}
    # one more document settles it
    names = [("/docs/guides/setup.md",), ("/docs/setup.md",)]
    assert match(names, nested)[0] == {names[0]: nested[1], names[1]: nested[0]}


def test_a_front_page_doesnt_make_other_pages_ambiguous():
    pages = [_page("index.md"), _page("a.md")]
    names = [("https://h.example/docs/a",), ("https://h.example/docs/",)]
    assert match(names[:1], pages)[0] == {names[0]: pages[1]}
    assert match(names, pages)[0] == {names[0]: pages[1], names[1]: pages[0]}


def test_a_file_of_another_type_or_another_site_isnt_the_page():
    pages = [_page("guide.md"), _page("a.md")]
    assert match([("guide.txt",)], pages)[0] == {}
    assert match([("https://h.example/guide.html",)], pages)[0]
    names = [("https://help.example/a",), ("https://help.example/guide",), ("https://other.example/guide",)]
    matched, prefix = match(names, pages)
    assert prefix == "help.example"
    assert set(matched) == set(names[:2])
