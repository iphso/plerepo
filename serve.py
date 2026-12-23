"""plerepo harness: one headless Claude Code session per task.

Claude Code runs in the serve container with its built-in file and shell tools turned off. It works
the task container through MCP:

- `task` (task_mcp.py): shell / read_file / write_file / edit_file in the task container, via
  taskbridge.Relay;
- the task's own MCP servers (documents, spreadsheets, mail, CAD), proxied through the relay;
- `plephys`: deterministic, unit-checked engineering calculations (find_tools -> describe_tool ->
  call_tool).

plephys is also installed into the task container at the start of each task (pure-Python wheels
pushed over the relay), so the agent can `import plephys` in scripts that read the project files.

Model access: the evaluator passes ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY. For local practice runs
a Claude subscription token (`claude setup-token`, sk-ant-oat...) may be given as the key; it is
handed to Claude Code as CLAUDE_CODE_OAUTH_TOKEN instead.
"""

from __future__ import annotations

import asyncio
import json
import datetime
import os
import pathlib
import re
import sys
import tempfile
from typing import Any

import taskbridge

HERE = pathlib.Path(__file__).resolve().parent
CLAUDE = "/opt/harness/claude/node_modules/.bin/claude"
WHEELS = pathlib.Path("/opt/harness/wheels")
EFFORT = os.environ.get("CLAUDE_EFFORT", "max")
STOP_BEFORE_SEC = 120
MAX_RUNS = 4
BACKOFF_SEC = 120
TASK_LIB = "/tmp/plelib"
BUILTIN_OFF = ["Bash", "Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "LS", "NotebookEdit",
               "NotebookRead", "WebFetch", "WebSearch", "BashOutput", "KillShell", "Monitor"]
RESUME = "Your previous run was interrupted. Continue the task where you left off; check the " \
         "deliverables you already wrote before redoing work."

SYSTEM = """\
You are a senior professional engineer completing a project deliverable. The project's files live in
a remote Linux container (no internet). Your local workspace is empty and is NOT where the work
happens: act on the container only through the `task` MCP tools (shell runs bash there, starting in
{workdir}; read_file / write_file / edit_file use container paths). {apps}

Engineering calculations: the `plephys` MCP server is a library of deterministic, unit-checked
engineering tools (electrical, mechanical, structural, civil, geotechnical, fire, construction,
CAD/BIM, cost). Use it instead of doing engineering arithmetic by hand:
find_tools("keywords") -> describe_tool(name) (read the equation, reference and validity) ->
call_tool(name, args_json). The same library is importable inside the task container:
`PYTHONPATH={lib} python3 -c "import plephys"` (e.g. `from plephys.elec import ...`), so scripts that
read the project files can call it directly. Code tables and project criteria are inputs: take them
from the project's own documents, not from memory. A constraint register is checked with
plephys.docs.register: c = plephys.docs.currency.build_corpus("<project folder>"), then
validate_register(read_register("<register.xlsx>"), c, cap_rows=150).format() -- it resolves each
row's document (current revision only), finds the cited clause and confirms every number of the
value is stated there. For every WRONG row read the clause and fix the real problem (a number the
clause does not state, a separator, a superseded document, a clause label it does not have);
never delete a governing requirement because the tool could not match it -- correct its document
/ clause citation instead. print(register_coverage(rows, c).format()) lists the normative clauses
no row cites, grouped by document, project documents first (documents=[...] narrows it; an
unknown name raises instead of returning nothing). Every item listed under a PROJECT document
(criteria, letters, RFIs, amendments, notes on drawings, data sheets, submittals, quotes, reports)
is either registered or consciously ruled out -- those are the requirements graders index.
Keep the requirements in a constraint graph that outlives your context:
g = plephys.docs.graph.ConstraintGraph(c, "/tmp/plework/constraints.json") (reloads it if it
exists). g.require(id, text, value, document, clause, subject=, op="<="|">="|"="|"in",
applies_to=[items]) checks the citation as you add it (fix a WRONG verdict at once);
g.check(id, demand, item=) records each design check (passed= for rules without a number);
requirements of different documents on one subject (same subject= key) that set different values
are conflicts until g.governs(winner, loser, why); g.rule_out(document, clause, why) records a
clause that does not apply. print(g.gaps().format()) lists wrong citations, conflicts, failing /
unchecked / thin checks and open project clauses; g.register_rows() gives the register rows
(breadth first, overruled and wrong ones left out) for write_register.
As-built data (laser-scan point clouds, survey
control) can be read with plephys.geom.scan: read_ply, fit_transform to the grid from control points,
wall_openings for openings / piers / spandrels along a wall line. Guide specifications (SpecsIntact
.SEC) can be edited with plephys.docs.specs: read_sec (agency/unit tailoring, notes dropped, project
numbering), drop_optional + renumber, write_docx / read_docx, and lint (unresolved [choices] and
blanks, approver codes, cross-references to the project manual, forbidden citations). Routed
services (tray, busway, pipe, duct) can be checked with plephys.geom.clash.clash_report (solid
clashes) AND plephys.geom.overhead.overhead_check (clear height under every overhead element
incl. sprinkler heads, access headroom between stacked pathways, sprinkler clear space /
obstruction / wide-obstruction rules, power-telecom separation, PDU dedicated space, one connected
network per service reaching its drawn entry point, and hard clashes between ANY two solids incl.
two segments of one run). Model clash gates count every pair of solids overlapping > tolerance,
also consecutive segments of one service at a bend or tee: segments must butt (end on the other's
face), never run through the corner -- build runs with polyline_to_segments(joints="butt") and
write the IFC with exactly those end points. Faces that meet share EXACTLY the same coordinate: never
"sink" a joint by 0.1 mm for contact -- mesh clash tests count any interpenetration, whatever the
stated tolerance. Run the final checks on the WRITTEN model: overhead_check(ifc_overhead_elements(
"model.ifc")) and plephys.geom.clash.ifc_mesh_clash("model.ifc") (must be n = 0; run it in the task
container), not on the script's own element lists.

How to work:
- Read the whole instruction, then inventory and read the project files it points to (drawings,
  specs, spreadsheets, correspondence, code/rule extracts) before deciding anything. Project
  documents override generic assumptions; note conflicts between documents explicitly.
- Requirements first. Before designing, go through EVERY rule, code, standard, specification and
  procedure document provided, clause by clause (not by skimming), and build a requirements register:
  id, source document + clause, the requirement in one line, the numeric limit and units, hard
  (safety / feasibility / code / contract) or soft, and how you will check it. Include clauses that
  seem obvious or generic (e.g. capacity factors that include self-weight, minimum widths and
  gaps, heights, spacings, ratios, intervals); missing one hard requirement can void the whole
  design. If a deliverable asks for a constraint/requirement register, it must list every
  applicable hard requirement from the documents, not just the ones that govern -- AND every
  governing input value the design depends on, each cited to the document it comes from:
  geometry (footprint and plan dimensions, heights incl. parapets, openings, as-built/surveyed
  positions and counts of elements), site and load parameters (e.g. exposure, elevation /
  topographic factors, velocity pressure, snow / seismic / soil parameters), material and product
  properties, and project criteria. A family of checks whose input is not registered loses its
  credit even if the check passes. One document per row; numbers written plainly (3941.02, never
  3,941.02 -- a separator turns one number into two and the row is wrong), current revisions only.
  ONE row per clause, at the clause number that states the requirement: a row citing the parent
  (3.7.8) or a sibling does not register 3.7.8.1. Go through every section you rely on clause by
  clause and give each clause that binds this scope its own row, also the ones without a number
  and the ones that look obvious; a missing one forfeits every item it governs. Rows citing a real
  clause with its own numbers are neutral at worst, so do not thin the register for "precision".
  What makes a row WRONG is a number the clause does not state, a superseded or foreign document, a
  clause the document does not have, or a row carrying more than 3 clauses, 8 numbers or one
  document. Numbers are counted over the value AND the requirement text together, so word the
  requirement without numbers, formulas, coordinates or element ids (those go in the items column).
  The value cell holds the governing value the clause sets for this scope, with its name ("Omega_0 =
  2.5"): the limit, factor, rate, quantity or product name as printed, the applicable table row's
  figure -- never a bare topic word ("cap", "table") where the clause gives a number, and never your
  design's results (member demands, capacities, chosen sizes, ratios).
  When a clause only gives a formula, a reduction or a selection, ALSO file one extra row at that
  same clause for the resulting PROJECT parameter, requirement starting "Evaluated for this project:"
  and the single evaluated number as value (a coefficient after its reduction, a period, a response
  or anchorage coefficient, a tributary weight, an as-built dimension after a correction). These are
  code / site parameters every later check uses, at most about a dozen, not design results. Write the
  register from your own reading, then find what you skipped with plephys.docs.draft_register(c,
  rows=mine, documents=[...]): one draft row per clause you do not cite yet, project documents
  first; keep every one that binds this scope (reword it, set its governing value), drop the rest,
  and repeat for each code or standard section you relied on. If the task states its own register
  rules or a row cap, those win; when a cap binds, put project documents and hard requirements
  first. Put the governing row of every governing document (criteria, AHJ letters, studies,
  surveys, scan reports, owner's basis of design / cost caps, drawing notes, catalogues and vendor
  data, the model, referenced codes) first, then the rest most governing first
  (plephys.docs.breadth_first(rows, c); g.register_rows() is already in that order). Never one row
  per repeated element (opening, panel, catalogue entry, tree, room) when one row citing the
  schedule / table / entity set covers them; give an element its own row only where its own value
  governs a check. Cite a clause the document actually has (section, note, table / schedule row,
  drawing note); where a governing position, height or count exists only in a model file, cite the
  model once per property set or entity class (Pset_..., the wall / opening class), with the tags in
  the items column: a tag, a scenario id or a survey point is not a clause. validate_register reports the
  row budget, rows that re-cite a clause and runs of rows enumerating repeated elements (collapse
  those).
  Rules without numbers (zoning, opening, attachment, detailing, procurement rules) need their own
  rows too: the families they govern are forfeited without them.
- Write a checker script that tests the design against EVERY register row, for every item
  (each zone, lift, member, run, scenario), recording each result with g.check, and re-run it
  after every change. A design is not done until every hard row passes with the margin stated and
  g.gaps() shows no wrong, conflict, fails or unchecked entries.
- Check every outflow (discharge to sewer / storm, effluent, exhaust, runoff, haul-off) against
  EVERY limit of the permit or local rule, constituent by constituent -- including what the process
  picks up from the system itself (metals dissolved from copper / galvanized / steel by cleaning or
  rinse water, residues, solids), using the documents' pickup / leach / concentration data; treat,
  dilute, re-route or haul any stream over a limit.
- Items under a special condition (damp / wet / outdoor, fire-rated, emergency / life-safety,
  hazardous, seismic, accessible) take that condition's own product, listing, assembly, cover,
  spacing and separation rules from the specs and codes: list the conditions per item and apply
  each rule to every item it touches before counting or pricing.
- Every component you place or price is one the documents permit for THAT location and duty (approved
  products, assembly types, terminations at line ends and changes of direction, support types), at
  the spacing given for that exact product: build a table of item -> permitted option -> clause ->
  required spacing / rating -> yours, and check every row.
- Columns that name something from a source (a class / crew position, item / equipment / panel /
  zone id, code, mark, classification) hold the EXACT token the source uses -- LINEMAN, not
  "Lineman / cable splicer": graders join tables on them, and a paraphrased key makes every value
  behind it unreadable. Put descriptions in a description column.
- Every reported quantity (deflection, drift, force, reaction, shear, count, area) is computed
  exactly as the governing document defines it -- the components it lists, the reference it is
  measured from, the load basis it names -- and nothing else. Graders recompute it and judge
  agreement: a value inflated "to be conservative" (an envelope of alternative readings, extra
  flexibilities the definition does not list, support / frame movement added to a deformation
  measured relative to the supports) fails exactly like a value that is too low. Conservatism
  belongs in the design margin, never in the reported number; give alternative readings in the
  narrative if useful, but report the defined one.
- When a deliverable declares a governing case / scenario / combination / check per item, compute
  it from your checker output: the case with the highest utilisation (demand / capacity) over all
  checks for that item, across every scenario the task defines -- never the one assumed to dominate.
- Do every number with a tool or a script; check key results a second way (hand check, limiting
  case, conservation, units).
- Deliverables are graded by a program that parses your files and re-derives everything from them
  literally. Geometry means exactly what is drawn: a rectangle/polygon/zone covers every point
  inside it, so a region that must not include an opening, void, exclusion or another region has
  to be split into pieces that tile around it -- a note saying "net of openings" does not count.
  Areas, counts and totals you report must equal what the drawn geometry gives. Before finishing,
  re-open your deliverable files with a fresh script (not your in-memory model) and check:
  no region overlaps a void/exclusion or another region unless allowed, coverage is complete,
  and every reported quantity matches the geometry in the files.
- Reported values are compared, in both directions, with an independent re-derivation from the
  project documents. A value that is higher than the documented method gives is as wrong as one
  that is lower: no padding, no rounding up "for safety", no picking the larger of two readings to
  be conservative, nothing carried over from an earlier iteration. When a quantity (deflection,
  demand, force, pressure...) is defined in the documents, implement that definition literally
  (quote it in your notes) -- including what it is measured relative to and which load
  combination / net effects it uses. A reported demand is the full result of the governing load
  combination, including counteracting terms with their factors (e.g. resisting dead load nets off
  an uplift demand); do not move load terms to the capacity side. Put conservatism in the design
  (capacity margins), never in the reported numbers.
- "Governing" means the case with the highest demand/capacity ratio across ALL scenarios and ALL
  check types (strength, uplift, shear, deflection, stability...) for that item -- compute every
  ratio and take the maximum; do not restrict to one load family.
- Every stage / phase / scenario has its own configuration: which equipment is installed, bypassed,
  isolated or reinstated, which valves are open, what is connected, which loads act. Evaluate each
  check in each stage's own configuration (e.g. a component bypassed while flushing is back in the
  path at turnover) -- never carry one configuration's numbers into another stage.
- Account for every source a limit applies to, including what the system itself contributes
  (materials leaching into water, self-weight, equipment heat, existing loads), not only what you add.
- Fix violations with the design variables the deliverable actually records (routes, quantities,
  equipment, sizes, sequence) and with means the documents allow. A mitigation that exists only in
  prose (an extra tank, procedure or device the files do not model) is invisible to the grader and
  the violation still counts.
- A hard limit cleared by a hair is not safe: the grader re-derives the quantity with its own run of
  the documented method, and a small formulation difference flips a 0.1 % margin into a violation
  that voids the item. Where your result sits within a few percent of a hard limit, either confirm
  you implemented the documents' exact formulation, inputs and time base, or move a design variable
  to gain margin -- a slightly costlier compliant design beats a cheaper non-compliant one.
- A constraint list in the instruction may summarize; the standards it cites still apply in
  full (e.g. access space between stacked pathways, clearances under every element the rule
  names). Read the cited clauses and add their requirements to the register and the checker.
  Points the design must connect to (service entries, taps, tie-ins) are taken from the drawings
  exactly; verify each network actually reaches them.
- Never drop records from a data set the documents give (weather hours, readings, schedule rows)
  because a field is missing: derive the field the way the documents or standard practice allow
  (e.g. wet bulb from dry bulb and dew point / RH with the psychrometric routines) and say so.
  Dropping records changes every annual total and the grader's re-run keeps them.
- When a requirement is relative to the best achievable design (e.g. "within 1 % of the optimum",
  "lowest-cost permitted option"), enumerate the alternatives the documents allow with a script and
  pick from the full search; check every candidate's eligibility against every rule (permitted
  types/methods for that location, clearances, end/terminal conditions) before ranking by cost.
- Specification / document-editing deliverables are read literally: no unresolved [choice] or
  _____ blank, no editor notes, cross-references only to sections in the project manual with their
  exact titles, codes the documents require (e.g. approver codes after G), no citations the
  project forbids; text for work, products or studies the scope excludes or assigns to others
  (other task orders, contracts, owner-furnished items) deleted or stated as excluded; and every project requirement that applies to a section must appear in it as
  an explicit, checkable statement with the governing value.
- Written determinations (memos, reviews, dispositions, verification notes, test / release packages,
  estimates) are graded statement by statement: a finding you made but did not write down, or wrote
  as a hedge, earns nothing. Before drafting, list every question the request asks and every item
  the governing procedure enumerates (each screen, criterion, condition, checklist line, required
  memo field), and give each one its own plain sentence with the call and its basis:
  * Every enumerated item gets its own determination, in its own section. An item whose input is
    not on file is INCONCLUSIVE (name the missing record) -- not "not applied", not omitted. Then
    apply the consequence the procedure attaches to an inconclusive or failed item to the overall
    disposition; one item that passes does not clear the others.
  * State absences as findings: what record, value, dimension, rating, property or study was looked
    for and is not on file, and what threshold a standard does not set. Where the files cannot
    support a value, say it cannot be evaluated from the files; an estimate from outside data is
    at most a labelled aside, never the answer.
  * Compare every record that states the same fact (narrative against data tables, calculation
    against drawing revision block, submitted against actually installed / as-found equipment,
    dates, addressees) and report each mismatch with both values and both sources. What is installed
    is what the field evidence shows (photos, nameplates, inspection notes, serial records), not
    what the application or submittal says. Check who had to be notified, sign or witness against
    who actually was.
  * When you find a premise wrong (a geometry, level, load, source, material, reference test), write
    the full chain in plain sentences: the premise as submitted; what the record shows is true at
    this location, with its value and the arithmetic behind it; that the submitted premise is
    rejected; and every downstream check or value that falls because it took its input from it.
    Rejecting those checks on some other ground does not say this.
  * A reference value (curve, test, limit, approval) counts only for the material, source, location
    and revision it was made for. If the record does not tie it to the thing being judged, say the
    two are different (or not shown to be the same), leave the criterion UNDETERMINED, name the new
    determination needed, and hold the dependent item open. Do not go on to evaluate against the
    unrelated value, even labelled provisional or contingent.
  * When the procedure lets a figure or result be given only after some confirmation (current state,
    a study, a survey) and that confirmation is not on file, withhold it: say it is withheld and
    pending what. A figure you derived yourself, a "maximum", or a fit / no-fit result put in its
    place is the same commitment; if shown at all it is labelled illustrative, and every section,
    record note and letter keeps the same pending status. Give each follow-up an owner in the record
    the request is about, not only in a new one.
  * Correction and change packages: use the numbering, designator and revision-mark conventions of
    the existing set for anything added; carry every consequence of the change into scope, cost and
    time (each affected sheet, marking / reissue effort, each day of delay the schedule logic gives);
    and account for every comment, instruction and bulletin on file by its number.
  * Every row of a disposition, status or review log must agree with itself and with every list
    built from it. An item that directs nothing here (wrong author or scope, superseded basis,
    undated, or already closed or decided in an earlier review and not reopened) is not a valid
    driver: its status says so, its ground is stated, it appears in every list of items ruled out,
    and its change-type field is none. A field that describes a change (type, sheets, quantity) is
    filled only where a change is actually made; a declined item makes none.
  * Rules often differ by state (before / after issue, advertised / not, new / existing): find the
    numbering, marking and paperwork rule for the state each item is really in, not the default.
  * For each rule you rely on say whether it applies here, yes or no, and why -- read the scope the
    rule itself states (end use, audience, project type, phase) and do not extend it to work it does
    not name; and whether a decision needs escalation, yes or no. Refer to a person only what the documents reserve to
    them. If the documents settle a point, settle it.
  * Where an approval, determination or verification is outstanding, the activity that depends on
    it is not committed, released or closed: say so, and say which activity is held (including
    downstream work by others). A list of items that can be released NOW contains only items with
    nothing outstanding -- if none qualifies, state that the list is empty.
  * Give comparisons both ways (difference and ratio, from unrounded inputs), and say which
    allowances (contingency, overhead, rounding, multipliers) are and are not in a figure.
  * Instructions on scope (what to price, flag, carry, leave alone) are rules: apply them literally.
    "Flag only where nothing matches" means a near match is not a match, and a flagged item is not
    also priced; make no change the instructions do not call for.
- Regenerate every deliverable from one final script run so all files agree; counts and totals
  that appear in more than one file must be identical.
- Write each deliverable exactly where, with the name and in the format the instruction asks,
  early; then improve it. Re-open what you wrote to confirm it is complete and readable.
- State assumptions, cite the governing code sections and document sources in the deliverable.
- You have about {minutes} minutes for this session (an independent reviewer will audit your
  deliverables afterwards and you will get its findings to fix). Reserve time to finish and
  verify the deliverables.
- End with a short summary: what you delivered and where, key results, assumptions.
"""


REVIEW_FILE = "/tmp/plereview/findings.md"

REVIEW_SYSTEM = """\
You are an independent checking engineer. Another engineer has just produced deliverables for the
task below; your job is to find everything that would make them non-compliant, wrong or
incomplete before they are issued. You have NOT seen their reasoning, and you must not trust their
own checks or their summary: derive the requirements yourself from the documents.

The project's files live in a remote Linux container (no internet). Act on it only through the
`task` MCP tools (shell runs bash there, starting in {workdir}). {apps}
The `plephys` MCP server (find_tools -> describe_tool -> call_tool) and
`PYTHONPATH={lib} python3 -c "import plephys"` provide deterministic engineering calculations.

Do NOT modify, move or delete any deliverable. Write only under /tmp/plereview/.
You have about {minutes} minutes. Write your findings file early and update it as you go.
"""

REVIEW_PROMPT = """\
TASK GIVEN TO THE ENGINEER:
<instruction>
{instruction}
</instruction>

THE ENGINEER'S CLOSING SUMMARY (claims, not evidence):
<summary>
{summary}
</summary>

Review procedure:
1. Read the instruction and every rule, code, standard, specification and procedure document in
   the project clause by clause. List every hard requirement (safety, feasibility, code, contract,
   deliverable format) with its source clause and numeric limit. Pay special attention to
   requirements that are easy to skip: load factors that include self-weight, minimum
   widths/gaps/clearances, heights, ratios, spacing and interval limits, geometric exclusions
   (openings, boundaries, overlaps), required fields and file formats.
2. Open every deliverable. Using your own scripts (read the files; do not reuse the engineer's
   checker), test every item (each zone, member, lift, run, scenario...) against every hard
   requirement. The deliverables will be graded by a program that parses them literally, so read
   them that way:
   - Geometry means what is drawn: a rectangle/zone covers everything inside it. Flag (HARD) any
     region that overlaps an opening, void, exclusion or another region, whatever the text says
     about netting it out, and any reported area/count/total that differs from the drawn geometry.
   - Recompute every reported demand/result value from the documents' own definition of that
     quantity (what it is measured relative to, which combination and net effects). Flag (HARD)
     any reported value that differs by more than ~2% in EITHER direction -- a conservative,
     padded or "larger reading" value fails exactly like an unconservative one. Where two readings
     are plausible, say which one the document's wording supports; do not endorse the larger one
     because it is safe. A demand is the net result of its load combination (counteracting terms
     included with their factors), not a gross load compared against a capacity that absorbs them.
   - The governing case must be the highest demand/capacity ratio across all scenarios and all
     check types; recompute it per item and flag any mismatch.
   - Check each stage/phase/scenario in its own configuration (what is bypassed, reinstated,
     isolated, connected); flag numbers carried from one stage to another, sources of a limited
     quantity that were ignored (e.g. contributions from the system's own materials), and fixes that
     exist only in prose rather than in the recorded design variables.
   - Flag (HARD) any hard limit the design clears by less than a few percent where your own
     re-derivation or a plausible reading of the documented method would put it over (the fix
     is more design margin; the reported value stays the one the document defines); and any
     choice that a requirement ties to the best/lowest-cost permitted alternative without a full
     search of the alternatives (check each candidate's eligibility rules yourself).
   - For specification/document deliverables: every unresolved [choice] or blank, editor note,
     cross-reference outside the project manual, missing required code, forbidden citation, and
     every applicable project requirement not stated in the section with its value is HARD.
   - For memos, reviews, dispositions, packages and estimates: from the request and the governing
     procedure, list every question asked and every enumerated item / required field, then find the
     sentence that answers each. HARD: an item with no determination of its own; an item called "not
     applied" or passed although its input is not on file (it is inconclusive, and the procedure's
     consequence follows); a missing statement that a record or value is not on file; a call that is
     hedged or referred to someone although the documents settle it; anything released, closed or
     committed while an approval it depends on is outstanding; a value taken from outside the files
     where they cannot support one; two records that disagree without both values being reported;
     equipment identified from a submittal where field evidence shows otherwise; a scope
     instruction not applied literally. Re-derive the overall disposition yourself from the
     procedure before reading theirs, and say if it differs.
     Over-caution is as wrong as over-claiming: also HARD is a call the record supports that was
     turned into "inconclusive", "conditional" or "refer to someone", or a rule applied outside the
     scope it states for itself. Do not ask for a downgrade merely because more records could exist;
     name the documented requirement whose required input is missing.
   - For registers, dispositions and logs: check each row against itself (status, ground, response,
     change type, sheets, closure) and against every list and total derived from it. An item that
     directs no change but is marked valid, or carries a change type, is HARD.
   Do not just reproduce the engineer's model: where your numbers agree with theirs, ask whether
   you both used the same questionable convention, and test the alternative the documents state.
3. If a deliverable is a register/list of constraints or requirements, compare it with your list
   and name every applicable requirement that is missing or has a wrong value. The register must
   also carry every governing INPUT value with its source (geometry such as footprint, heights,
   parapets, openings, as-built element positions/counts; site and load parameters; material /
   product properties; project criteria) -- list each missing input as HARD. Run
   plephys.docs.register.validate_register and register_coverage on it (see the system notes):
   list every WRONG row you confirm by reading the clause (thousands separators, numbers the
   clause does not state, clauses the document does not have), every value cell holding a design
   result instead of the numbers its clause prints, every normative clause of a document in use that
   binds the scope and has no row of its own (a parent or sibling citation does not count), every
   run of rows listing repeated elements one by one (collapse them unless each element's own value
   governs a check), every key column (class, id, code, mark) whose entries are not the exact
   tokens of the source,
   every reported quantity computed differently from the document's definition of it (an envelope
   or "conservative" reading included), every
   position / height / count taken from a model file without a row citing that model entity, and
   every uncovered requirement
   that applies as HARD.
   Recompute every declared governing case from the checks and flag any that disagree.
4. Check that deliverables are where, named and formatted as the instruction asks and agree
   with each other (quantities, totals, ids).

Write {review_file} (mkdir -p /tmp/plereview): a numbered list, most severe first, each with the
requirement and source clause, the deliverable/file and items affected, the evidence (your numbers vs
theirs), and the concrete fix. Mark each HARD or SOFT. If you find nothing wrong, say what you
checked. End your reply with the same list.
""".replace("{review_file}", REVIEW_FILE)

FIX_PROMPT = """\
An independent checking engineer audited your deliverables against the project documents. Their
findings are below. For each one: verify it against the documents (they can be wrong); if it is
right, fix the design and regenerate every affected deliverable from your final script, then
re-run your full checker. Add any requirement they list that is missing from your requirements
register / constraint register deliverable. Do not break anything that already passes. You have
about {minutes} minutes; keep the deliverables in a valid, complete state at all times.

<findings>
{findings}
</findings>

First sort the findings. (a) A limit on a continuous result (concentration, load, flow, deflection,
clearance, annual use) that the design may exceed. (b) A fact or reading: a count, an identification,
a classification, which note or addendum applies, how many of a part, a conclusion in a memo.

For (b) the reviewer has no more authority than you. Go back to the source (re-open the sheet, re-read
the exact sentence) and keep your answer unless the document's own words or marks show it wrong; quote
them when you change it. A deliberate reading you already reasoned out is not overturned because
another one is possible, and two readings are never averaged, added together or split.

For (a) a hard limit is not settled by argument. If the reviewer, or your own model, finds that a hard limit
is exceeded -- or is cleared by less than about 1 percent -- under a method or data treatment the
documents support, change the design so it passes under BOTH your reading and
theirs, with margin: another route, size, quantity, setpoint, sequence or paid-for option the
deliverable files record. Do this even though
it costs somewhat more; one failed hard limit voids the whole item, while the extra cost only trims
its score. This does not apply where the rule itself fixes a discrete size or an exact ratio (a
standard rating, a table row, a minimum number of sets, "not less than" met exactly by a catalogue
value): meeting it exactly complies, and going a size up is over-provision that is penalised too.
When the limit competes with a "close to the best achievable" requirement, judge each reading on its
own terms: a reading that tightens the limit also lowers the best design achievable under it, so
search again for the best design that is feasible under the stricter reading and compare with THAT
one, never with the optimum of the looser reading. "No design passes both" is only shown by such a
search. A limit exceeded under a supported reading outranks a small shortfall from the best. Reported values still follow the documents' own definition. These do NOT resolve such a
finding: a contingency or monitoring step in the narrative, a cost quoted for a measure you did not
adopt, a sensitivity note, a recommendation that someone rule on it. Keep the original design only if
no permitted change passes both readings, and then say so. Before you finish, print the margin of
every hard limit for every item and check that none is left on a hair.

For findings about written determinations, change the sentence that carries the call; do not add a
caveat elsewhere and leave the call as it was. The both-readings rule above is for designs, not for
these: when the documents settle a question, keep the definite answer. Weaken a call to inconclusive,
conditional or "needs a decision" only when you can cite the documented requirement and the specific
input it needs that is not on file.

End with a short summary of what you changed and the final key results."""


def model_env(home: pathlib.Path, relay: taskbridge.Relay) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()}
    key = env.get("ANTHROPIC_API_KEY") or env.get("MODEL_API_KEY") or ""
    if key.startswith("sk-ant-oat"):
        env.pop("ANTHROPIC_API_KEY", None)
        env["CLAUDE_CODE_OAUTH_TOKEN"] = key
        if env.get("ANTHROPIC_BASE_URL", "").rstrip("/") == "https://api.anthropic.com":
            env.pop("ANTHROPIC_BASE_URL")
    # Only the declared model may be called (the gateway answers 403 to any other), so
    # Claude Code's background and subagent model aliases all resolve to it.
    model = env.get("MODEL_NAME", "claude-opus-5-5")
    for alias in ("ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                  "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                  "CLAUDE_CODE_SUBAGENT_MODEL"):
        env[alias] = model
    env.update(HOME=str(home), DISABLE_AUTOUPDATER="1", API_FORCE_IDLE_TIMEOUT="0", DISABLE_TELEMETRY="1",
               DISABLE_ERROR_REPORTING="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
               IS_SANDBOX="1", PATH="/opt/harness/node/bin:" + env.get("PATH", "/usr/bin:/bin"))
    return relay.env(env)


async def install_plephys(session: taskbridge.Session) -> str:
    """Push the wheels and unpack them into TASK_LIB in the task container."""
    wheels = sorted(WHEELS.glob("*.whl"))
    if not wheels:
        return "no wheels in the bundle"
    await session.exec(f"rm -rf {TASK_LIB} /tmp/plewheels && mkdir -p {TASK_LIB} /tmp/plewheels")
    for w in wheels:
        await session.write_file(f"/tmp/plewheels/{w.name}", w.read_bytes())
    r = await session.exec(
        f"cd /tmp/plewheels && python3 -c \"import zipfile,glob;"
        f"[zipfile.ZipFile(w).extractall('{TASK_LIB}') for w in glob.glob('*.whl')]\" && "
        f"PYTHONPATH={TASK_LIB} python3 -c 'import plephys, pint; print(\"plephys ok\")'",
        timeout_sec=300)
    return (r.get("output") or "").strip()[-500:]


async def configure(session: taskbridge.Session, relay: taskbridge.Relay,
                    home: pathlib.Path) -> tuple[pathlib.Path, str]:
    servers: dict[str, Any] = {
        "task": {"command": sys.executable, "args": [str(HERE / "task_mcp.py")],
                 "env": {"TASK_RELAY_URL": relay.url, "TASK_WORKDIR": session.workdir}},
        "plephys": {"command": sys.executable, "args": ["-m", "plephys.server"],
                    "env": {"HOME": str(home), "MPLCONFIGDIR": str(home / ".mpl")}},
    }
    apps = []
    for s in session.mcp_servers:
        if s["name"] in servers:
            continue
        servers[s["name"]] = {"type": "http", "url": relay.mcp_url(s["name"])}
        apps.append(f"`{s['name']}`")
    cfg = home / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": servers}, indent=2))
    note = (f"The project also offers applications through these MCP servers: {', '.join(apps)}; "
            "use them for the project's email, documents, spreadsheets, drawings and records."
            if apps else "")
    return cfg, note


def parse(stream: pathlib.Path) -> dict[str, Any]:
    out: dict[str, Any] = {"session": None, "result": None, "is_error": False, "usage": {},
                           "cost": 0.0, "texts": [], "tools": 0, "subtype": None}
    if not stream.exists():
        return out
    for line in stream.read_text(errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        out["session"] = ev.get("session_id") or out["session"]
        if ev.get("type") == "assistant":
            for block in (ev.get("message") or {}).get("content") or []:
                if block.get("type") == "text" and block.get("text", "").strip():
                    out["texts"].append(block["text"].strip())
                elif block.get("type") == "tool_use":
                    out["tools"] += 1
        elif ev.get("type") == "result":
            out.update(result=ev.get("result"), is_error=bool(ev.get("is_error")),
                       usage=ev.get("usage") or {}, cost=ev.get("total_cost_usd") or 0.0,
                       subtype=ev.get("subtype"))
    return out


LIMIT_RE = re.compile(r"limit\b.*?resets\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*\(UTC\)", re.I | re.S)


def limit_reset_wait(text: str | None, now: datetime.datetime | None = None) -> float | None:
    """Seconds until a usage limit resets, from a message like 'resets 8:20pm (UTC)'."""
    m = LIMIT_RE.search(text or "")
    if not m:
        return None
    hour, minute = int(m.group(1)) % 12 if m.group(3) else int(m.group(1)), int(m.group(2) or 0)
    if (m.group(3) or "").lower() == "pm":
        hour += 12
    now = now or datetime.datetime.now(datetime.timezone.utc)
    reset = now.replace(hour=hour % 24, minute=minute, second=0, microsecond=0)
    if reset <= now:
        reset += datetime.timedelta(days=1)
    return (reset - now).total_seconds() + 60


THROTTLE_RE = re.compile(r"\b(429|529)\b|rate.?limit|overloaded|usage limit|weekly limit", re.I)


def throttled(r: dict[str, Any]) -> bool:
    """The run ended because the model endpoint refused for load / quota, not because of the work."""
    return bool(r["is_error"] and isinstance(r["result"], str) and len(r["result"]) < 600
                and THROTTLE_RE.search(r["result"]))


def minutes(session: taskbridge.Session, stop_before: float) -> str:
    left = session.time_left()
    return "unlimited" if left is None else str(max(1, int((left - stop_before) // 60)))


def reserves(session: taskbridge.Session) -> tuple[float, float]:
    """Seconds kept back from the work phase for review and for fixing, sized to the budget."""
    left = session.time_left()
    if left is None:
        return 0.0, 0.0
    if left < 25 * 60:          # too short for a review round: work until the end
        return 0.0, 0.0
    review = min(max(0.12 * left, 6 * 60), 25 * 60)
    fix = min(max(0.15 * left, 8 * 60), 30 * 60)
    return review, fix


class Runner:
    def __init__(self, session, env, home, cfg):
        self.session, self.env, self.home, self.cfg = session, env, home, cfg
        self.runs: list[dict[str, Any]] = []
        self.n = 0

    async def run(self, prompt: str, system: str, *, sid: str | None, stop_before: float,
                  label: str, tools_off: list[str], keep_answer: bool = True) -> dict[str, Any]:
        """One Claude Code session (resuming `sid` if given), retried/resumed on errors."""
        r: dict[str, Any] = {}
        attempt = throttles = 0
        while attempt < MAX_RUNS:
            left = self.session.time_left()
            if left is not None and left < stop_before + 120:
                break
            stream = self.home / f"stream{self.n}-{label}.jsonl"
            self.n += 1
            argv = [CLAUDE, "-p", "--output-format", "stream-json", "--verbose",
                    "--model", os.environ.get("MODEL_NAME", "claude-opus-5-5"),
                    "--effort", EFFORT, "--mcp-config", str(self.cfg), "--strict-mcp-config",
                    "--append-system-prompt", system, "--disallowedTools", ",".join(tools_off),
                    "--permission-mode", "bypassPermissions",
                    *(["--resume", sid] if sid else [])]
            fh = stream.open("wb")

            async def on_line(line: bytes, fh=fh):
                fh.write(line if line.endswith(b"\n") else line + b"\n")
                fh.flush()

            try:
                await taskbridge.run_process(argv, self.session, env=self.env,
                                             cwd=str(self.home / "workspace"),
                                             stdin=prompt.encode(), on_line=on_line,
                                             stop_before_sec=stop_before,
                                             log_prefix=f"claude[{label}]: ")
            finally:
                fh.close()
                r = parse(stream)
                self.runs.append(r)
            text = r["result"] if isinstance(r["result"], str) and r["result"].strip() else \
                (r["texts"][-1] if r["texts"] else "")
            r["answer"] = text
            if keep_answer and text:
                self.session.final_message = text
            sid = r["session"] or sid
            r["sid"] = sid
            await self.session.log(f"claude {label} run {attempt}: subtype={r['subtype']} "
                                   f"error={r['is_error']} tools={r['tools']} cost=${r['cost']:.2f}")
            if not r["is_error"] and r["result"] is not None:
                break
            left = self.session.time_left()
            wait = limit_reset_wait(r["result"] if isinstance(r["result"], str) else None)
            if wait is not None:        # usage limit: sleep until it resets, then resume
                if left is not None and left < stop_before + wait + 300:
                    await self.session.log(f"claude {label}: usage limit resets in {wait:.0f} s, "
                                           "after the time budget; stopping")
                    break
                await self.session.log(f"claude {label}: usage limit, waiting {wait:.0f} s")
                await asyncio.sleep(wait)
                if sid:
                    prompt = RESUME
                continue
            if throttled(r):            # rate limit without a stated reset: back off, keep the attempt
                wait = min(60 * 2 ** throttles, 900)
                throttles += 1
                if (left is None and throttles > 40) or \
                        (left is not None and left < stop_before + wait + 300):
                    await self.session.log(f"claude {label}: still rate limited at the end of the budget")
                    break
                await self.session.log(f"claude {label}: rate limited, retry in {wait} s")
                await asyncio.sleep(wait)
                if sid and (r["tools"] or r["texts"] or prompt == RESUME):
                    prompt = RESUME
                continue
            throttles = 0
            if not sid or (left is not None and left < stop_before + BACKOFF_SEC + 300):
                break
            await asyncio.sleep(BACKOFF_SEC * (attempt + 1) if r["tools"] == 0 else 10)
            prompt = RESUME
            attempt += 1
        return r

    def usage(self) -> dict[str, int]:
        usage: dict[str, int] = {}
        for r in self.runs:
            for k, v in r["usage"].items():
                if isinstance(v, int):
                    usage[k] = usage.get(k, 0) + v
        return usage


async def solve(session: taskbridge.Session) -> str:
    with tempfile.TemporaryDirectory(prefix="cc-", dir=os.environ.get("HOME") or "/tmp",
                                     ignore_cleanup_errors=True) as scratch:
        home = pathlib.Path(scratch)
        (home / "workspace").mkdir()
        async with taskbridge.Relay(session) as relay:
            try:
                await session.log("plephys in task container: " + await install_plephys(session))
            except Exception as e:  # noqa: BLE001 -- the MCP server still works without it
                await session.log(f"plephys install in task container failed: {e}")
            cfg, apps = await configure(session, relay, home)
            env = model_env(home, relay)
            runner = Runner(session, env, home, cfg)
            review_res, fix_res = reserves(session)

            # 1. work
            stop = STOP_BEFORE_SEC + review_res + fix_res
            system = SYSTEM.format(workdir=session.workdir, apps=apps, lib=TASK_LIB,
                                   minutes=minutes(session, stop))
            work = await runner.run(session.instruction, system, sid=None, stop_before=stop,
                                    label="work", tools_off=BUILTIN_OFF)

            # 2. independent review (fresh context), 3. fix (resume the work session)
            if review_res and work.get("sid") and (work["tools"] or work["texts"]):
                stop = STOP_BEFORE_SEC + fix_res
                rsys = REVIEW_SYSTEM.format(workdir=session.workdir, apps=apps, lib=TASK_LIB,
                                            minutes=minutes(session, stop))
                review = await runner.run(REVIEW_PROMPT.format(instruction=session.instruction,
                                                               summary=work.get("answer") or ""),
                                          rsys, sid=None, stop_before=stop, label="review",
                                          tools_off=BUILTIN_OFF + ["Task", "Agent"],
                                          keep_answer=False)
                findings = await read_findings(session, review)
                if findings:
                    await runner.run(FIX_PROMPT.format(findings=findings,
                                                       minutes=minutes(session, STOP_BEFORE_SEC)),
                                     system, sid=work["sid"], stop_before=STOP_BEFORE_SEC,
                                     label="fix", tools_off=BUILTIN_OFF)
    usage = runner.usage()
    cache = usage.get("cache_read_input_tokens", 0)
    await session.usage(os.environ.get("MODEL_NAME", "claude-opus-5-5"),
                        usage.get("input_tokens", 0) + cache
                        + usage.get("cache_creation_input_tokens", 0),
                        usage.get("output_tokens", 0), cache)
    if not any(r["tools"] or r["texts"] for r in runner.runs):
        raise RuntimeError(f"claude produced nothing: {runner.runs[-1] if runner.runs else 'no run'}")
    return session.final_message or "Stopped before a final answer; work is in the task container."


async def read_findings(session: taskbridge.Session, review: dict[str, Any]) -> str:
    try:
        r = await session.exec(f"cat {REVIEW_FILE} 2>/dev/null", timeout_sec=60)
        text = (r.get("output") or "").strip()
    except Exception:  # noqa: BLE001
        text = ""
    if not text:
        text = (review.get("answer") or "").strip()
    return text[:60000]


if __name__ == "__main__":
    taskbridge.run(solve)
