"""The controller page's Settings tab knows A1111's options from a list of its own, which has to match those there are."""
import json

from test.helpers import ROOT


def test_the_page_lists_the_options_there_are(initialize):
    from modules import shared
    listed = {item["key"]: (item["label"], item["default"], item["section"])
              for item in json.loads((ROOT / "controller" / "a1111_settings_schema.json").read_text(encoding="utf-8"))["items"]}
    # Those that cannot be saved are explanations between the others.
    assert listed == {key: (option.label, option.default, option.section[1]) for key, option in shared.opts.data_labels.items() if not option.do_not_save}
