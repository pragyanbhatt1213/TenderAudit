"""Synthetic cases independent of the public benchmark."""
import pytest

from tender_extraction.eligibility import extract_structured_requirements, exemption_status, to_inr


def parse(*pages):
    return extract_structured_requirements([dict(page=i, text=s) for i,s in enumerate(pages,1)], document_id="x")


def work(*pages):
    row, = parse(*pages)["eligibility_requirements"]
    return row


def test_compound():
    r = work("One similar work of ₹9 lakh OR two similar contracts worth ₹5 lakh each during the last three years.")
    assert r["operator"] == "OR" and r["lookback_years"] == 3
    assert [a["minimum_value_each_inr"] for a in r["alternatives"]] == [900000,500000]


def test_pct_pages():
    r = work("Three similar completed works each costing 35% of estimated cost OR",
             "two similar works each 55% OR one similar work 75%.")
    assert len(r["sources"]) == 2
    assert [a["minimum_value_pct"] for a in r["alternatives"]] == ["35","55","75"]


def test_hindi():
    r = work("विगत पांच वर्षों में एक कार्य रू० ५० लाख या दो अलग-अलग कार्य रू० २५-२५ लाख।")
    assert r["lookback_years"] == 5
    assert r["alternatives"][1]["minimum_value_each_inr"] == 2500000


def test_aggregate():
    assert work("Two similar projects with aggregate value INR 45 lakh")["alternatives"][0]["minimum_total_inr"] == 4500000


def test_unrelated():
    for text in ["GST registered for three years", "Two similar projects during the last 5 years", "One similar work of 30%"]:
        assert not parse(text)["eligibility_requirements"]


@pytest.mark.parametrize("text,scope,basis", [
    ("Turnover of ₹12 lakh in each of the last three financial years", "bidder","each_year"),
    ("OEM average annual turnover Rs. 17 lakh", "oem","average_annual"),
    ("Minimum Average Annual Turnover of the bidder (For 4 Years) 80 Lakh", "bidder","average_annual"),
    ("Turnover ₹6 lakh in any one year", "bidder","any_one_year"),
    ("Aggregate turnover ₹5 lakh","bidder","aggregate")])
def test_basis(text, scope, basis):
    r = work(text)
    assert r["subject"] == scope and r["turnover_basis"] == basis


@pytest.mark.parametrize("raw,want", [("₹ १,५०,०००",150000),("0.10 crore",1000000),
    ("रूपये पन्द्रह लाख मात्र",1500000),("रुपये दस लाख",1000000),("रु० 15 लाख",1500000),
    ("10 lac",1000000),("0",0),("",None)])
def test_money(raw,want):
    assert to_inr(raw) == want


def test_scope():
    e = parse("MSME bidders are exempt from EMD subject to submission of valid Udyam registration certificate. "
              "No exemption for MSME bidders for turnover and experience.")["exemptions"]
    assert exemption_status(e,"mse","emd") == "conditional"
    assert e[0]["required_proof"]
    assert exemption_status(e,"mse","experience") == "not_allowed"
    assert exemption_status(e,"mse","turnover") == "not_allowed"
    assert exemption_status(e,"startup","emd") == "not_stated"


def test_relaxation():
    e = parse("Startup bidders are eligible for experience relaxation only. MSE purchase preference is applicable.")["exemptions"]
    assert exemption_status(e,"startup","experience") == "allowed"
    assert exemption_status(e,"startup","turnover") == "not_stated"
    assert exemption_status(e,"mse","emd") == "not_stated"


def test_duplicate_proof():
    c = parse("Bidder must upload PAN Card.", "Bidder must submit PAN Card. Bidder must submit GST certificate if applicable.")["checklist"]
    assert len(c)==2 and len(c[0]["sources"])==2 and c[1]["applicability"]=="conditional"


def test_seller():
    rows = parse("Document required\nfrom seller\nPAN Card,Certificate (Requested\nin ATC)\n*If claiming exemption")["checklist"]
    assert [r["label"] for r in rows] == ["PAN Card","Certificate (Requested in ATC)"]


def test_negated():
    assert not parse("The bidder need not submit PAN card.")["checklist"]


def test_conflict():
    rows = parse("MSE Relaxation for Years Of Experience and Turnover\nNo",
                 "MSE bidders are exempt from turnover.")["exemptions"]
    assert exemption_status(rows,"mse","turnover") == "conflict"
    assert rows[0]["source"]["page"] == 1



def test_written_mismatch():
    assert parse("EMD ₹90,000 (rupees one lakh only)")["review_notes"]


def test_and():
    assert work("One similar work Rs. 3 lakh AND two similar works ₹4 lakh each")["operator"] == "AND"


def test_release_guard_requires_review_for_unqualified_prose():
    from api.tenders import _flag_unverified_terms
    terms = parse("MSE bidders are eligible for EMD exemption. One similar project worth ₹12 lakh.")
    assert len(_flag_unverified_terms(terms)) == 2
    assert terms["exemptions"][0]["status"] == "ambiguous"
    assert terms["eligibility_requirements"][0]["verification_status"] == "review_required"
    assert terms["exemptions"][0]["source"]["exact_text"]
