import pandas as pd

from src.features.ratios import (
    CASH_TAGS,
    DEBT_TAGS,
    IFRS_CASH_TAGS,
    IFRS_DEBT_TAGS,
    clean_quarterly,
    get_tag_value,
)


def _units(entries):
    return {"units": {"USD": entries}}


def _entry(end, val, form="10-Q", filed=None):
    return {"end": end, "val": val, "form": form, "filed": filed or end}


def test_get_tag_value_picks_candidate_with_most_data():
    facts = {
        "facts": {
            "us-gaap": {
                DEBT_TAGS[0]: _units([_entry("2020-03-31", 100), _entry("2020-06-30", 110)]),
                DEBT_TAGS[1]: _units(
                    [_entry("2019-12-31", 90), _entry("2020-03-31", 100), _entry("2020-06-30", 110)]
                ),
            }
        }
    }

    result = get_tag_value(facts, DEBT_TAGS)

    assert len(result) == 3
    assert (result["tag_used"] == DEBT_TAGS[1]).all()


def test_get_tag_value_returns_empty_when_no_candidate_matches():
    facts = {"facts": {"us-gaap": {}}}

    result = get_tag_value(facts, DEBT_TAGS)

    assert result.empty


def test_get_tag_value_ifrs_fallback_for_foreign_filers():
    """Regression test: foreign private issuers (e.g. BUD) file under the
    ifrs-full taxonomy with different tag names, not us-gaap."""
    facts = {
        "facts": {
            "us-gaap": {},
            "ifrs-full": {
                IFRS_DEBT_TAGS[0]: _units([_entry("2020-12-31", 500, form="20-F")]),
                IFRS_CASH_TAGS[0]: _units([_entry("2020-12-31", 50, form="20-F")]),
            },
        }
    }

    df_debt = get_tag_value(facts, DEBT_TAGS)
    df_cash = get_tag_value(facts, CASH_TAGS)
    assert df_debt.empty and df_cash.empty

    ifrs_debt = get_tag_value(facts, IFRS_DEBT_TAGS, taxonomy="ifrs-full")
    ifrs_cash = get_tag_value(facts, IFRS_CASH_TAGS, taxonomy="ifrs-full")

    assert not ifrs_debt.empty
    assert not ifrs_cash.empty
    assert ifrs_debt["val"].iloc[0] == 500


def test_clean_quarterly_accepts_foreign_filer_forms():
    """Regression test: 20-F/6-K rows (foreign private issuers) must survive
    the filing-form filter, not just 10-Q/10-K."""
    df = pd.DataFrame(
        [
            _entry("2020-12-31", 100, form="20-F"),
            _entry("2021-06-30", 110, form="6-K"),
            _entry("2021-09-30", 120, form="8-K"),
        ]
    )

    cleaned = clean_quarterly(df)

    assert set(cleaned["end"].dt.strftime("%Y-%m-%d")) == {"2020-12-31", "2021-06-30"}


def test_clean_quarterly_empty_input_returns_empty():
    assert clean_quarterly(pd.DataFrame()).empty
