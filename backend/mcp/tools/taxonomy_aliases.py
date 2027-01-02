"""Common names for taxonomy nodes that the node labels do not contain.

``suggest_clause_families`` ranks nodes by label, by path, and by the aliases in the two maps below.
The keys are node ids from ``etl/taxonomy/ma/*.yaml`` and ``etl/taxonomy/tax/*.yaml``;
``test_taxonomy_aliases.py`` fails when a key is not a node of those files. A node
that is missing from the database is skipped, so a stale key is harmless at run time.

Write an alias in lowercase, the way a lawyer would type the concept. An alias that
equals the concept ranks its node first, so give each alias to one node only. A group
stands for all the nodes below it, so it can hold an alias that fits several of them.
"""

from __future__ import annotations

# Groups with no nodes below them. No section carries their id, so a filter on one
# finds nothing. The tax taxonomy holds the concepts of "Tax Matters".
UNLABELED_GROUP_IDS = frozenset({"ma.nav.covenants.tax"})

TAXONOMY_ALIASES: dict[str, tuple[str, ...]] = {
    # Structure and closing
    "ma.structure.merger": ("merger structure", "constituent corporations"),
    "ma.structure.purchase_and_sale": ("equity purchase",),
    "ma.tender.back_end_merger": ("second-step merger",),
    "ma.closing.deliverables": ("closing deliveries",),
    "ma.spac.pipe": ("pipe investment", "pipe financing", "subscription agreement"),
    # Consideration
    "ma.consideration.merger_consideration": ("merger consideration", "conversion of shares", "per share price"),
    "ma.consideration.earnout": ("earnout", "earn-out", "contingent consideration"),
    "ma.consideration.cvr": ("cvr", "contingent value right"),
    "ma.consideration.deposit": ("earnest money", "good faith deposit"),
    "ma.consideration.rollover": ("rollover",),
    "ma.equity.awards": ("equity awards",),
    "ma.exchange.dissenting_shares": (
        "appraisal rights",
        "appraisal",
        "dissenters rights",
        "dissenting shares",
    ),
    "ma.price_adjustment.mechanism": ("purchase price adjustment", "post-closing adjustment", "true-up"),
    "ma.price_adjustment.escrow": ("adjustment escrow", "working capital escrow"),
    "ma.price_adjustment.dispute_resolution": ("accounting firm dispute", "neutral accountant"),
    # Representations
    "ma.rep.absence_of_changes": ("absence of changes",),
    "ma.rep.no_other_reps": ("disclaimer of other representations",),
    "ma.rep.non_reliance": ("non-reliance", "anti-reliance"),
    "ma.rep.fairness_opinion": ("fairness opinion",),
    "ma.rep.full_disclosure": ("10b-5 representation",),
    # Interim period
    "ma.conduct.ordinary_course": ("ordinary course of business covenant", "interim operating covenants"),
    "ma.conduct.negative_covenants": ("conduct of business restrictions", "interim covenants"),
    "ma.conduct.no_control": ("gun-jumping", "gun jumping"),
    "ma.access.public_announcements": ("press release", "publicity"),
    # Deal protection
    "ma.noshop.non_solicitation": (
        "no-shop",
        "no shop",
        "non-solicitation of acquisition proposals",
        "exclusivity",
        "exclusive dealing",
        "window shop",
    ),
    "ma.noshop.go_shop": ("go-shop", "go shop"),
    "ma.noshop.unsolicited_proposal_exception": ("window-shop exception", "unsolicited acquisition proposal"),
    "ma.noshop.standstill_waiver": ("standstill",),
    "ma.recommendation.board_recommendation": (
        "change of recommendation",
        "adverse recommendation change",
        "change in recommendation",
    ),
    "ma.recommendation.change_superior_proposal": (
        "fiduciary out",
        "superior proposal exception",
    ),
    "ma.recommendation.change_intervening_event": ("intervening event",),
    "ma.recommendation.match_right": ("matching rights", "match rights", "matching right", "right to match"),
    "ma.approval.stockholder_meeting": ("shareholder meeting", "special meeting"),
    "ma.approval.force_the_vote": ("force the vote",),
    "ma.approval.voting_agreements": ("voting agreement", "support agreement"),
    "ma.takeover.statutes": ("anti-takeover statutes",),
    "ma.takeover.rights_plan": ("poison pill", "shareholder rights plan", "rights agreement"),
    # Efforts and approvals
    "ma.efforts.general": ("efforts covenant",),
    "ma.regulatory.antitrust_filings": ("antitrust approval",),
    "ma.regulatory.remedies": ("regulatory remedies",),
    "ma.regulatory.cfius": ("foreign investment review", "national security review"),
    # Financing
    "ma.financing.debt_commitment": ("debt financing", "debt commitment letter"),
    "ma.financing.equity_commitment": ("equity financing", "equity commitment letter"),
    "ma.financing.limited_guarantee": ("guaranty", "guaranties", "guarantee", "guarantees"),
    "ma.financing.cooperation": ("debt financing cooperation", "cooperation with financing"),
    "ma.financing.source_protections": ("xerox provisions", "lender protective provisions"),
    # Employees and other covenants
    "ma.employee.comp_benefits_continuation": ("employee benefits covenant",),
    "ma.employee.section_280g": ("golden parachute", "280g"),
    "ma.dando.indemnification": (
        "d&o indemnification",
        "director and officer indemnification",
        "directors and officers indemnification",
    ),
    "ma.dando.tail_insurance": ("d&o insurance", "d&o tail", "tail policy"),
    "ma.listing.stock_exchange": ("listing",),
    "ma.restrictive.non_compete": ("non-compete", "noncompete", "noncompetition", "covenant not to compete"),
    "ma.restrictive.non_solicit": ("non-solicit",),
    "ma.transaction_litigation": ("stockholder litigation", "shareholder litigation"),
    "ma.transition_services": ("tsa", "transition services agreement"),
    "ma.release": ("release", "general release", "seller release"),
    # Conditions
    "ma.condition.reps_bringdown": ("bring-down", "bringdown", "bring-down condition"),
    "ma.condition.no_mae": ("mae condition", "no mae condition"),
    "ma.condition.financing": ("financing out", "financing contingency"),
    # Termination
    "ma.termination.outside_date": ("drop-dead date", "end date", "termination date", "long-stop date"),
    "ma.termination.fee.target": (
        "termination fee",
        "break-up fee",
        "breakup fee",
        "company termination fee",
        "break fee",
    ),
    "ma.termination.fee.reverse": (
        "reverse break-up fee",
        "reverse breakup fee",
        "parent termination fee",
        "buyer termination fee",
        "rtf",
    ),
    "ma.termination.right.superior_proposal": (
        "superior proposal termination right",
        "fiduciary termination right",
    ),
    # Indemnification
    "ma.indemn.obligation": ("indemnification", "indemnity"),
    "ma.indemn.survival": ("survival", "survival period"),
    "ma.indemn.cap": ("cap", "liability cap", "indemnity cap", "cap on indemnity", "cap on indemnification"),
    "ma.indemn.basket": ("basket",),
    "ma.indemn.escrow": ("escrow", "indemnity escrow", "indemnification escrow", "escrow fund"),
    "ma.indemn.rwi": (
        "rwi",
        "representations and warranties insurance",
        "representation and warranty insurance",
    ),
    "ma.seller_representative": ("stockholder representative", "shareholder representative"),
    # Remedies
    "ma.specific_performance": ("equitable relief", "injunctive relief"),
    "ma.forum_selection": ("forum selection", "submission to jurisdiction", "jurisdiction", "venue", "exclusive forum"),
    "ma.governing_law": ("choice of law",),
    "ma.jury_waiver": ("jury trial waiver",),
    # Definitions
    "ma.nav.definitions": ("definitions",),
    "ma.mae.definition": (
        "mae",
        "material adverse effect",
        "material adverse change",
        "mac",
        "company material adverse effect",
    ),
    "ma.mae.carveout": ("mae carveout", "mae carveouts", "mae exceptions", "mac carveouts"),
    "ma.mae.disproportionate_effect": ("disproportionate effect", "disproportionate effects", "disproportionate impact"),
    "ma.def.knowledge": ("knowledge definition", "knowledge qualifier"),
    "ma.def.superior_proposal": ("superior proposal", "superior proposal definition"),
    "ma.def.acquisition_proposal": ("acquisition proposal", "takeover proposal"),
    "ma.def.fraud": ("fraud",),
    "ma.def.marketing_period": ("marketing period",),
    "ma.def.working_capital": ("net working capital", "working capital definition"),
    # Tax: deal treatment and elections
    "tax.treatment.reorganization": (
        "tax-free reorganization",
        "section 368",
        "368(a)",
        "368(a) reorganization",
        "plan of reorganization",
    ),
    "tax.treatment.section_351": ("351 exchange",),
    "tax.treatment.blocker": ("blocker", "blocker corporation"),
    "tax.election.entity_classification": ("check-the-box", "check the box election"),
    "tax.opinion.closing_condition": ("tax opinion",),
    "tax.opinion.cooperation": ("tax representation letters", "tax representation letter"),
    # Tax: transfer, withholding, returns, contests, refunds
    "tax.withholding.provision": ("withholding rights", "withholding taxes"),
    "tax.grossup.obligation": ("gross-up", "tax gross-up"),
    "tax.contest.pre_closing_control": ("control of tax contests",),
    "tax.returns.pre_closing": ("tax returns",),
    "tax.refund.ownership": ("tax refunds", "tax refund"),
    "tax.cooperation.tax_sharing_termination": ("tax sharing agreements",),
    # Tax: indemnity
    "tax.indemnity.obligation": ("tax indemnity", "tax indemnification"),
    "tax.indemnity.pre_closing_taxes": ("pre-closing tax indemnity",),
    "tax.nav.indemnity.straddle": ("straddle period", "straddle period allocation"),
    # Tax: regimes, reps, attributes
    "tax.international.cfc": ("controlled foreign corporation",),
    "tax.international.pfic": ("pfic",),
    "tax.passthrough.reit": ("reit status",),
    "tax.rep.firpta": ("firpta", "section 1445", "section 897"),
    "tax.rep.section_355": ("spin-off tax representation", "355 distribution"),
    "tax.rep.reportable_transactions": ("reportable transactions",),
    "tax.attribute.nol": ("nol", "nols", "net operating loss"),
    "tax.attribute.section_382": ("section 382", "382 limitation", "ownership change limitation"),
}

# Names that cover only a part of what the node's label covers. Such a name still finds its
# node first, but the match is a "proxy", not "canonical": a count of the label is not a
# count of the concept. "338(h)(10) election" finds the label of every Section 338 and 336
# election. Put an alias here when some clauses with the label would not be about it.
#
# A label can join several subjects, as in "Severability; Counterparts". A concept inside one
# part of such a label is a "proxy" too, with no alias here. If one part names the whole
# label, as "dissenting shares" does, put it in TAXONOMY_ALIASES.
NARROWER_ALIASES: dict[str, tuple[str, ...]] = {
    "ma.structure.merger": ("reverse triangular merger",),
    "ma.structure.purchase_and_sale": ("stock purchase", "share purchase"),
    "ma.tender.offer": ("exchange offer",),
    "ma.tender.offer_conditions": ("minimum tender condition",),
    "ma.tender.back_end_merger": ("section 251(h)", "short-form merger"),
    "ma.closing.deliverables": ("closing certificates",),
    "ma.spac.trust_account": ("trust account waiver",),
    "ma.consideration.exchange_ratio": ("collar", "fixed exchange ratio", "floating exchange ratio"),
    "ma.consideration.earnout": ("milestone payments",),
    "ma.consideration.buyer_securities": ("registration rights",),
    "ma.financing.structure": ("cash on hand",),
    "ma.consideration.rollover": ("management rollover",),
    "ma.equity.awards": ("stock options", "restricted stock units", "rsu"),
    "ma.exchange.procedures": ("exchange agent", "letter of transmittal"),
    "ma.price_adjustment.mechanism": ("working capital adjustment", "net working capital adjustment"),
    "ma.rep.absence_of_changes": ("no mae rep",),
    "ma.rep.anti_corruption_sanctions": ("fcpa", "ofac", "export controls"),
    "ma.rep.privacy_cybersecurity": ("data security",),
    "ma.noshop.standstill_waiver": ("don't ask don't waive",),
    "ma.approval.voting_agreements": ("drag-along", "drag-along rights", "lock-up agreement"),
    "ma.takeover.statutes": ("section 203",),
    "ma.efforts.general": ("reasonable best efforts", "commercially reasonable efforts"),
    "ma.regulatory.antitrust_filings": (
        "hsr", "hsr act", "hsr filing", "hart-scott-rodino", "antitrust efforts", "regulatory efforts",
    ),
    "ma.regulatory.remedies": ("hell or high water", "divestiture commitment"),
    "ma.regulatory.cfius": ("cfius",),
    "ma.financing.limited_guarantee": ("limited guaranty", "parent guaranty"),
    "ma.listing.stock_exchange": ("nasdaq listing", "nyse listing"),
    "ma.restrictive.non_solicit": ("employee non-solicitation", "no-hire"),
    "ma.termination.willful_breach_liability": ("willful breach", "benefit of the bargain"),
    "ma.indemn.basket": ("tipping basket",),
    "ma.indemn.sandbagging": ("pro-sandbagging", "anti-sandbagging"),
    "ma.assignment": ("anti-assignment",),
    "ma.damages_waiver": ("consequential damages", "punitive damages", "lost profits"),
    "ma.def.fraud": ("fraud exception", "fraud carveout", "fraud carve-out"),
    "tax.election.338h10": (
        "338(h)(10)",
        "338(h)(10) election",
        "section 338(h)(10) election",
        "336(e)",
        "336(e) election",
        "section 336(e) election",
        "338(g)",
        "section 338 election",
    ),
    "tax.election.754": ("754 election", "section 754 election"),
    "tax.allocation.purchase_price": ("section 1060", "1060 allocation"),
    "tax.transfer.allocation": ("stamp taxes", "sales and use taxes"),
    "tax.withholding.form_delivery": ("form w-9", "w-9", "w-8", "firpta certificate"),
    "tax.rep.firpta": ("usrphc", "united states real property holding corporation"),
    "tax.rep.reportable_transactions": ("listed transactions",),
}
