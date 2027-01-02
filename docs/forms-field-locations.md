# How the Forms scorer identifies a field

An answer is correct only when it belongs to the right field. If two rows
both say “Name”, finding a name somewhere on the page cannot tell us which
row it belongs to. An empty answer box and a missing row also convey
different information.

The input is Markdown. It can omit the source coordinates, merge headings
or change reading order. The scorer reconstructs the relationship between
each prompt and its answer from the remaining evidence. Pin the dataset
and scorer revisions when comparing systems.

## Locating two fields under one heading

Suppose a source form has two rows for dependents. Both rows have a name and a
region. The first name reads Robin and the second name is blank. If the test
only checks the names, both rules can still record the full width of the table.

```json
{
  "metadata": {
    "field_locations": {
      "n1": {"anchor": "Name", "header": "Name", "body_row": 1, "body_rows": 2, "column": 1, "width": 2},
      "n2": {"anchor": "Name", "header": "Name", "body_row": 2, "body_rows": 2, "column": 1, "width": 2}
    }
  },
  "test_rules": [
    {"type": "form_field", "id": "n1", "label": "Dependent 1 — Name", "value_type": "text", "value": "Robin"},
    {"type": "form_field", "id": "n2", "label": "Dependent 2 — Name", "value_type": "text", "value": ""}
  ]
}
```

| Name | Region |
| --- | --- |
| Robin | North |
| | South |

The two names above pass. Moving Robin to the second row loses the first
answer and gives the second field someone else's value. Removing the second
row breaks the evidence for the ordinal positions. Writing Casey into its
empty first cell costs credit for that field alone.

A numbered amount can have two printed identifiers. The row
“Allowed expenses 81100 + 32.89 • 16” assigns 32.89 to field 81100 on
line 16. The printed page establishes the caption, any spending limit
and both identifiers. Emphasis and a split across cells preserve that
evidence. The code, amount and margin must share a table row.

A table can omit the margin when the full prompt and field code identify
one local answer. An implicit blank needs its own cell. A missing cell,
a competing answer column or a row of numbers continuing below can make
the assignment ambiguous. A printed zero is an answer.

An arrow between two boxes separates their answers. A rule for the
destination must identify both its own line and the source code. Changing
one amount leaves the other box intact. Check a separately labelled copy
against its own box, including when a copy contradicts the first entry.

## Choosing the evidence

Use the visible source page to identify a caption, row, column, or response
boundary. A location belongs in `metadata.field_locations`, keyed by the
stable `form_field` rule ID. This map applies to sparse rules. When a page
has an authoritative FormNode tree, the tree describes its structure.

Provide positive integer positions and dimensions up to 10,000. Omit unused
coordinates. The reader ignores a location with unknown keys, incorrect types
or out-of-range dimensions. A column must fit the declared width. A row,
including its span, and the blank tail must fit the declared row count.

| Printed structure | What to record |
| --- | --- |
| Numbered row under a named column | `row` and `header`. Use `anchor` when the surrounding table identifies the owner. |
| Ordinal body row | One-based `body_row` and `column`, full `body_rows` and `width`, and the printed headings. Include unscored positions in the dimensions. |
| One answer spanning consecutive ruled lines | Set `body_span` to the number of lines, including its first line. Check that the input really is continuous. |
| Captions printed inside the first response row | Set `first_row_in_header` for layouts that share those cells. |
| Empty rows at the end of a table | `blank_tail` counts verified empty final rows. An omission in the middle can still shift every later entry. |
| Side-by-side checklist owners | Record the row caption in `row`, its owner in `header` and the competing column in `other_header`. Use `anchor` and `until` to distinguish repeated sections. Where both owners appear, the output must tie the mark to the right owner by column or explicit inline labels. |
| Repeated text or checkbox option | Use the section's `anchor`, the exact `option`, and a closing `until` caption when it bounds the response. A row and column can also locate a repeated option. |
| Multiple physical lines of one entry | Set `line_of` to the single shared caption and `until` to the next printed field. Use consecutive `body_row` indices, the same `body_rows` total, and an `anchor` when the caption repeats. Keep each widget separate. The scorer checks surviving breaks and the order of collapsed text. When an empty ruled area has more printed lines than scored entries, set both `blank_tail` and `body_rows` to the physical line count. Keep the scored rows consecutive from 1. Each needs its own blank marker. Writing beyond the last scored line also contradicts that final blank. |
| Short text code in a small square | When the printed instructions require a code, use a text rule with `code_entry`. A checked glyph in an empty code field counts as an invented value. Verify the input type in the instructions, since neighboring checkboxes may have the same appearance. |
| Date split across ordered boxes | Use the complete printed caption as `header`, set `width` to the digit count, and specify `date_order` as `dmy` or `mdy` only when the component boxes establish the order. The order applies to that field alone. An explicit format on the caption takes precedence. |
| Character boxes above a row of captions | Use the same printed `prefix` line and the one-based starting box in `column` for each entry. Count the last numeric entry as one unit. Matching requires the complete caption row and the following printed line in order. |
| Inline write-ins between prompts | Set `inline`, the printed `anchor` and the closing `until` caption. For separate write-ins after a checkbox, include each `column` and the full `width` of the run. |
| One numbered date and signature strip | Set `shared_signature` on the date and `until` to the printed signing instruction. Keep the date and signature presence as separate rules. A shared, unruled signature area on a blank page gives no evidence about the number or identity of signers. |
| Components of one input | `part_of` names the full printed prompt, with `column` and `width` describing the components. A single visible blank can represent the complete undivided input. |
| Separate boxes around a printed @ | Use a shared `anchor`, `unit` of `@`, `width` of two and a one-based `column`. A lone placeholder without a separator can leave both sides unidentified. |
| Two appearances of a mutually exclusive control | Give just those two rules the same `exclusive_pair` key. The scorer also checks local captions, competing marks and which state was actually selected. |

An empty text slot, an omitted answer and an unchecked box can look alike
after conversion. A blank cell can preserve a text slot when its boundaries
are intact. An empty cell or a text placeholder alone does not establish an
unchecked state. An entered zero in a currency field remains a value even
when decimal zeros also appear on the blank form.

Use a rule's `printed_value_prefix` for a verified printed part of its answer
area, such as a country code or an instruction before the input. Preserve the
entered portion in `value`. A prefix by itself cannot supply a missing filled
answer. A continuation after a printed instruction can still add a value to
an empty field.

If a printed note marker such as `❹` follows a caption, record the glyph in
`printed_value_prefix`. The scorer can then read `Registration code 4:` as
the same caption. A digit after the colon or attached to the entered code
remains part of the answer.

A caption can introduce one row of character boxes. The scorer compares the
entire row, including when a second copy presents the code in another layout.
An explicit blank, a new prompt or multiple detached rows break that link.
When a form repeats a caption for several people, include the person's
section in the rule. A bare caption alone may leave ownership ambiguous.

For a nonnegative whole amount or count, set `integer_boxes` on the rule
to the number of printed digit positions. Exclude the currency symbol, sign
box and fixed cents. Keep the unpadded whole number in `value`. Six digit
positions let `000126` and `£126.00` represent the same amount. Accounting
parentheses or a percent sign can change its meaning. Leave this attribute
off account numbers, dates and identifiers.

## When a selection control disappears

Some PDF exports preserve the printed instruction but drop the selection
widget. Verify the rendered release and the original template before
removing a checkbox rule. For a sparse reference, `metadata.unmarked_options`
can list the complete printed prompts that have no visible mark or control.
Only prompts containing at least three word tokens after normalization are
eligible. Repeat a prompt once per occurrence on the page.

This list adds no fields or points to the denominator. An explicit selection
on a matching, otherwise unclaimed line is a critical extra claim. Marking
several choices on one such line costs at most one claim for that line.
Omitted and unchecked marks are neutral. A detached mark or incomplete
caption may lack enough evidence to assign the claim. Keep the usual
checkbox rule for every visible control.

## Where the scorer infers ownership

The reader turns Markdown and HTML into the same cells, tokens, controls
and explicit blanks. It finds candidate captions, restricts them to their
sections, then chooses a sequence of non-overlapping captions in reading
order. Unused captions can still identify fields in reordered blocks.

For a table with row labels and fewer columns than the source, the reader
can skip empty spacers while keeping the remaining columns in order.
A swap must still count as a swap. On other layouts, such as a table
without row labels or a cell spanning several columns, the reader can use
similarity to reference values to pick an alignment. An answer before a
caption can also need a value match. These inferences can give false
credit. Check them by moving a value or changing one of two equal answers
and inspecting both fields.

## Counting correct answers

Use `result = score_forms(ref, markdown)`. The field index in
`result.field_matches` points into `ref.items` and excludes anchors. Each
scored field appears once, including a blank or an unchecked option.

| Field match | Meaning |
| --- | --- |
| `True` | The scorer linked the answer to the field and accepted it. |
| `False` | The scorer recorded a field error, including a missing answer. |
| `None` | The output gave insufficient evidence to check this field individually. |

`result.field_accuracy` divides the number of matches by the number of
scored fields. For example, two matches, one error and one unresolved field
give 2/4. The value is `None` when there are no scored fields. To pool pages,
sum the three counts in `result.metadata()["field_counts"]` across pages,
then divide the total matched count by the sum of all three totals.

If several fields share a caption, one occurrence of the expected value
can preserve page credit. It stays unverified for an individual field
when the expected value alone determined the assignment.

The published `result.score` still uses severity, coverage and grouping.
A repeated omission can count once toward a severity limit while leaving
several field errors. Extra fields, dropped printed IDs and table structure
affect the page score separately. A value found somewhere in a flattened
table can preserve content credit even when the row is unknown. That field
stays unverified in the match count.

For a new output format, start with the cells and tokens in
`forms_v2_inputs.py`. Check the field and the text it owns before changing
value comparison in `forms_v2_values.py`. The scoring policy in
`forms_v2_score.py` takes the resulting field decisions and has no Markdown
parser or provider configuration.

## How the page score differs

The page takes the lowest of the proportional score, the severity score
and twice the coverage. Each field contributes its largest loss once.
The proportional score is `1 − total loss / (number of fields + 3)`.

| Error | Example | Field loss | First severity penalty |
| --- | --- | ---: | ---: |
| Critical | A changed digit or an invented answer | 1 | 0.10 |
| Major | A missing filled value or a lost signature | 0.5 | 0.05 |
| Minor | A missing blank or a typo | 0.2 | 0.01 |

Further critical and major errors in each class cost the same penalty
times the smaller of one and ten divided by the number of fields. Minor
penalties total at most 0.15. A changed single choice counts once. When
a supported noncritical error affects every instance in a group of at
least three, the severity calculation discounts one occurrence.

Coverage uses the higher of two fractions, all checkable fields located
and populated fields located. An unlocated empty cell under a recognized
table heading leaves the first denominator. Coverage below one half can lower the
final score.

## Verifying a change

1. Inspect the released PDF. A blank source template can explain a missing
   widget, but the released PDF determines what the parser saw.
2. Run `forms_reference` and `score_forms` on the saved output and on
   `render_reference(ref)`. Inspect the event's item, lane, reading and kind.
   Reference rendering checks consistency and cannot validate the source.
3. Swap two values, remove a marker, insert a contradictory copy, flip one
   checkbox and write a value into a blank. Check the target and its neighbors.
   A page score can stay fixed when a cap or another loss controls it.
4. Replay the same predictions with the old and new scorers on one release.
   Then hold the scorer fixed and change only the annotations. Inspect fields
   that gain or lose credit even when the page total is unchanged.

The matching code lives in `forms_v2.py` and its sibling modules.
`forms_v2_grids.py` resolves table coordinates. `forms_v2_slots.py` combines
readings for dates, amounts, fields, records and options. Each reader returns a
mapping from reference item index to a reading. Omit a key for an unrecognized
layout. Use `None` for a recognized field with an unresolved answer. Conflicting
readings from these readers leave the field unresolved.
