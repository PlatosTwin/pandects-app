"""Ids of the example agreement, for the API reference.

The request form of the reference fills in `example` on required parameters and on
free-text list parameters, and leaves every other parameter empty. A visitor can send
the form as it is, so those examples together must return data.

The agreement is Cisco's purchase of Splunk. Everyone may read it in full, and the home
page shows both sections (`frontend/client/data/example-agreement.json`).
"""

EXAMPLE_AGREEMENT_UUID = "0fda38e0-7c88-50ad-ae06-b69ce29d868e"
# Section 7.3, Expenses and Termination Fees.
EXAMPLE_SECTION_UUID = "062c57c1-f2aa-59d8-9e67-10211ffac76b"
# Section 1.8, Effect on Company Capital Stock. It has tax clauses on withholding.
EXAMPLE_TAX_SECTION_UUID = "4bdef534-165d-57b3-80b2-16b1ff93ade5"
