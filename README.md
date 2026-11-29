# IDA Search

An IDA Pro 9.x plugin that brings [010 Editor](https://www.sweetscape.com/010editor/manual/Find.htm)-style type-aware binary search to IDA, with five search backends ranging from raw byte matching to decompiled pseudocode search.

## Installation

Place this directory under your IDA plugins folder (for example `~/.idapro/plugins/ida-search/`). The `ida-plugin.json` manifest tells IDA to load `ida_search.py` on startup.

Alternatively, install via [HCLI](https://hcli.docs.hex-rays.com/):

```
hcli plugin install ida-search
```

## Quick Start

1. Press **Alt-B** for quick byte search, or **Alt-Shift-B** to open the advanced search form.  Both default to **case-insensitive** matching.
2. Type a value followed by a comma and a type specifier:

| Input | What it searches for |
|---|---|
| `453f,h` | Hex bytes `0x45 0x3F` |
| `0x100,i32` | Signed 32-bit integer `256` |
| `2.5,lf` | Double-precision float `2.5` |
| `hello,t` | Text string `"hello"` in all IDB encodings |
| `915..919,range` | Any constant in [915, 919] via microcode/ctree |
| `6B29FC40-CA47-1067-B31D-00DD010662DA` | GUID in Windows and RFC 4122 byte layouts |
| `192.0.2.42` | Packed and textual IPv4 forms through Magic |
| `2024-03-31..2024-03-31,timestamp` | A full day in common timestamp formats |
| `EXCEPTION_PRIV_INSTRUCTION,idc` | The value IDA's IDC namespace gives that symbol |
| `hello,u|b64` | UTF-8/16/32 text encoded as Base64 |
| `hello` | All types (auto-detect) |

3. Results appear in a chooser window. The **Match** column explains which
   typed interpretation produced each hit. Double-click to jump to an address.
4. Use **Ctrl-B** / **Ctrl-Shift-B** to navigate to next/previous match.

## Advanced Search Form
![alt text](img/advanced.png)
Press **Alt-Shift-B** to open the unified search form.  It provides:

- **Pattern input** with a live pipeline and generated-pattern preview.
- **Match case** checkbox (unchecked by default).  When unchecked, text searches are case-insensitive.  Check it for exact-case matching.
- **Defined code only** checkbox (unchecked by default).  Restricts the instruction operand backend to instructions IDA has already disassembled.  See [Defined code only](#defined-code-only).
- **Endian selector** (Little / Big / Both) -- shown automatically when relevant.
- **Backend checkboxes** to select which search strategies to run:

| Checkbox | Backend | What it searches |
|---|---|---|
| Byte search | `ByteSearchBackend` | Raw bytes via `bin_search` (always available) |
| Instruction operands | `InsnOperandBackend` | `decode_insn` at every offset, or only at defined instructions (always available) |
| Microcode | `MicrocodeBackend` | Hex-Rays microcode operands (globals, immediates, call targets, helpers, strings, float constants; requires decompiler) |
| CTree | `CTreeBackend` | Decompiled AST nodes and switch case values (requires decompiler) |
| Pseudocode text | `PseudocodeTextBackend` | Substring in decompiled output (requires decompiler) |

The form shows which backends are applicable for the current input.  Hex-Rays backends are hidden when the decompiler is not available.

Multiple backends can be checked at once -- each produces its own results window.

## Input Syntax

Basic format: `value,type` -- the last comma separates the value from the
source type. If no comma is present, **Magic** auto-detect mode tries all
eligible sources.

Encoded searches use `value,source|transform|transform`. A transform without
an explicit source uses Magic, so `hello,b64` means `hello,magic|b64`.
Transforms run after text encoding and numeric endianness have produced
concrete bytes. Transformed pipelines use the byte backend only.

### Text Types

| Alias | Name | Description |
|---|---|---|
| `t` | Text | Searches using all IDB encodings |
| `a` | ASCII String | ASCII + Latin-1 |
| `u` | Unicode String | UTF-8, UTF-16, UTF-32 (endian-aware) |
| `e` | EBCDIC String | EBCDIC (cp500) |

Text searches are **case-insensitive by default**.  To match exact case, check **Match case** in the advanced form (Alt-Shift-B).

### Hex / Masked Bytes

| Alias | Name | Description |
|---|---|---|
| `h` | Hex Bytes | Hex bytes, optionally without spaces. Use `?` or `.` for wildcard nibbles. |
| `m` | Masked Bytes | Per-bit masks using `?` or `.`. Every byte must be space-separated. |

**Hex Bytes examples:**

```
45 3f,h             -> bytes 0x45, 0x3F
0x41 0x42 0x43,h    -> bytes with 0x prefix
45 ?? 3f,h          -> 0x45, <any>, 0x3F
45 4? ?f,h          -> high nibble 4, then low nibble F
45 4. .f,h          -> same using "." as the wildcard alias
{41; 42; 43},h      -> C-style array syntax
```

**Masked Bytes examples:**

```
0b1?00001,m         -> matches 'A' (0x41) or 'a' (0x61)
0b1.00001,m         -> same using "." as the wildcard alias
0x41/0x20,m         -> same, using explicit byte/mask pair
0o1?1,m             -> octal with masked digit
```

### GUID Types

| Alias | Name | Description |
|---|---|---|
| `guid`, `g` | GUID | Complete canonical GUID in Windows mixed-endian and RFC 4122 byte layouts. Canonical dashed GUIDs are auto-detected with or without braces. |
| `guidex`, `gx` | GUID (parts) | Complete GUID layouts plus the first DWORD in both byte orders and the trailing 8-byte array. Explicit-only; not used by Magic. |

**GUID examples:**

```
{6B29FC40-CA47-1067-B31D-00DD010662DA},guid
6B29FC40-CA47-1067-B31D-00DD010662DA       -> Magic auto-detects it
6B29FC40CA471067B31D00DD010662DA,guidex    -> full and partial patterns
```

Use `guidex` when a program compares or stores a GUID field-by-field. Its
4-byte partial patterns can produce broad matches, so it must be selected
explicitly.

### Network Indicators

| Alias | Name | Description |
|---|---|---|
| `ipv4`, `ip4` | IPv4 | Strict dotted decimal, packed in network byte order |
| `ipv6`, `ip6` | IPv6 | Compressed/expanded IPv6 without scope IDs |
| `mac` | MAC | Six-byte EUI-48 in colon, hyphen, or Cisco dotted notation |

All three participate in Magic. A bare indicator therefore searches both its
packed bytes and existing text encodings. Explicit suffixes search only the
packed representation. IPv4 leading-zero notation, IPv6 scope IDs, reversed
byte layouts, and EUI-64 values are intentionally rejected.

### Timestamps

The `timestamp` / `ts` umbrella accepts ISO-8601 dates and datetimes and emits
every applicable representation below. Explicit aliases restrict the search
to one format.

| Alias | Representation |
|---|---|
| `unix32` | Signed 32-bit Unix seconds, little and big endian |
| `unix64` | Signed 64-bit Unix seconds, little and big endian |
| `unixms` | Signed 64-bit Unix milliseconds, little and big endian |
| `filetime` | Windows FILETIME, little endian |
| `dosdate` | Packed DOS date/time, little endian |
| `dotticks` | .NET ticks, little endian |
| `webkit` | WebKit microseconds since 1601, little endian |
| `oledate` | OLE Automation double, little endian |

An explicit `Z` or numeric offset has one interpretation. A naive date/time
emits both UTC and machine-local interpretations, identified separately in
the Match column. Exact dates mean midnight.

Date ranges use `..`. Date-only endpoints include whole calendar days, so
`2024-03-31..2024-03-31,timestamp` covers that complete day. Local day bounds
respect DST and can span 23 or 25 hours. Datetime endpoints remain exact;
mixing a date endpoint with a datetime endpoint is rejected.

Typed timestamp ranges search semantic constants and raw bytes. Raw numeric
intervals are compressed into masked patterns rather than enumerated.

### Encoded-data transforms

| Transform | Description |
|---|---|
| `b64`, `base64` | Standard and URL-safe Base64, canonical plus three embedded-stream alignments |
| `url`, `urlencode` | RFC 3986, fully escaped, case variants, and form-style spaces |
| `hexstr` | Upper/lower contiguous, spaced, and `\\xHH` strings |

Base64 requires at least three represented source bytes and must be the last
stage because embedded alignment patterns contain wildcard boundaries. URL
and hex transforms can chain before it, for example `hello,u|url|b64`.
Masked source patterns such as `4?,h|b64` are rejected.

Transform expansion is deduplicated after every stage and limited to 512
patterns. If Magic or all text encodings exceed that budget, select an
explicit source such as `a`, `u`, or `ipv4`.

### Integer Types

| Alias | Name | Width |
|---|---|---|
| `i8` | Signed Byte | 1 |
| `u8`, `db` | Unsigned Byte | 1 |
| `i16` | Signed Short | 2 |
| `u16`, `dw` | Unsigned Short | 2 |
| `i32` | Signed Int | 4 |
| `u32`, `dd` | Unsigned Int | 4 |
| `i64` | Signed Quad | 8 |
| `u64`, `dq` | Unsigned Quad | 8 |
| `i128` | Signed Octa | 16 |
| `u128`, `xmm` | Unsigned Octa | 16 |
| `i256` | Signed ymm | 32 |
| `u256`, `ymm` | Unsigned ymm | 32 |
| `i512` | Signed zmm | 64 |
| `u512`, `zmm` | Unsigned zmm | 64 |

Integer values accept decimal, `0x` hex, `0o` octal, and `0b` binary prefixes.

### Address

| Alias | Name | Description |
|---|---|---|
| `addr`, `ea`, `address` | Address | Hexadecimal value whose width is inferred from the digit count |

The value is always read as hexadecimal, with or without an `0x` prefix, and
the storage width is derived from how many digits were typed: `401000,addr`
searches for a 3-byte value, `00401000,addr` for a 4-byte one. Address
participates in Magic.

### Range

| Alias | Name | Description |
|---|---|---|
| `range`, `r` | Range | Searches for any integer in [low..high] (inclusive) |

Range searches find numeric constants whose value falls within the given bounds.  Both bounds are inclusive.  Values accept decimal, `0x` hex, `0o` octal, and `0b` binary prefixes.

**Examples:**

```
915..919,range              -> any constant in [915, 919]
915..919,r                  -> same (short alias)
0x1018FD20..0x1018FD54,range -> address range
915..919                    -> Magic auto-detects the .. syntax
```

Generic `range` is applicable to semantic backends (Instruction Operand,
Microcode, CTree). Typed timestamp ranges additionally carry storage width
and byte order, allowing compressed raw-byte range search. Pseudocode text
does not search ranges.

### Float Types

| Alias | Name | Width |
|---|---|---|
| `f`, `f32`, `float` | Float | 4 |
| `lf`, `f64`, `double` | Double | 8 |

### IDC Symbols

| Alias | Name | Description |
|---|---|---|
| `idc` | IDC Symbol | Resolves a single IDC constant or symbol to its value |

`idc.eval_idc` knows two useful kinds of names: IDC constants such as
`EXCEPTION_PRIV_INSTRUCTION`, and database names such as
`another_exception_handler`, which resolves to the address the name denotes.
Both search as numbers, so the semantic backends find them wherever the value
is used while the byte backend looks for its packed bytes.

```
EXCEPTION_PRIV_INSTRUCTION,idc  -> 0xC0000096
EXCEPTION_SINGLE_STEP,idc       -> 0x80000004
another_exception_handler,idc   -> 0x1400600D8
```

Values that need more than 32 bits search as quadwords, everything else as
dwords, and the width is reported in the Match column. Negative results such
as `BADADDR` take the database's address width and search as their unsigned
two's complement: `FF FF FF FF FF FF FF FF` in a 64-bit IDB, `FF FF FF FF` in
a 32-bit one.

Only a bare identifier is evaluated. IDC executes arbitrary expressions,
including function calls with side effects, so anything else --
`patch_byte(0x401000, 0x90)`, say -- is rejected before IDC sees it. Names
IDC does not know raise a parse error instead of silently searching nothing.

Resolution goes through `ida_expr.eval_idc_expr`, the call `idc.eval_idc`
wraps. `eval_idc` refuses any result that comes back as a 64-bit value, which
on a 32-bit database is every constant above `0x7FFFFFFF` -- NTSTATUS codes
included.

Because `idc` has rank 4, Magic also tries it for every input, which means a
bare `EXCEPTION_PRIV_INSTRUCTION` finds both the constant and the literal
text. `,idc` is exact and searches only the resolved value.

### Magic (Auto-Detect)

When no type specifier is given (no trailing `,alias`), the plugin tries all types with rank < 5 and unions the results.

`rank` is the parser priority used by auto-detect mode. Lower-rank types are considered first, and higher-rank types can be excluded from Magic mode entirely.

## Search Backends

The plugin supports five search backends, each trading speed for semantic accuracy:

| # | Backend | Speed | Requires | What it searches |
|---|---|---|---|---|
| 1 | **Byte Search** | Fastest | Nothing | Raw bytes via `bin_search` |
| 2 | **Instruction Operand** | Fast | Nothing | `decode_insn` at every offset (or defined instructions only), checks `op_t.value`/`op_t.addr` |
| 3 | **Microcode** | Slow | Hex-Rays | Microcode operands via `mba.for_all_ops` (constants, strings, helper names) |
| 4 | **CTree** | Slow | Hex-Rays | Decompiled AST (`cfunc_t.body`) -- numeric/string/float literals, object references, and switch case values |
| 5 | **Pseudocode Text** | Slow | Hex-Rays | Substring match in decompiled pseudocode output |

### Which terms work with which backends?

This is the `accepts` field of each `BackendSpec`, and the form's
"Backend applicability" preview reads the same data.

| Backend | Numbers | Text | Bytes | Floats | Ranges |
|---|---|---|---|---|---|
| Byte Search | yes | yes | yes | yes | typed |
| Instruction Operand | yes | -- | -- | -- | yes |
| Microcode | yes | yes | -- | yes | yes |
| CTree | yes | yes | -- | yes | yes |
| Pseudocode Text | yes | yes | -- | yes | -- |

### When to use which backend

- **Byte Search** (default): fastest, finds raw byte patterns anywhere in the binary.  Use for known byte sequences, strings, or constants whose encoding you understand.
- **Instruction Operand**: finds constants used as instruction immediates or memory references, regardless of how the bytes are laid out.  Good for finding all references to a specific address or constant.  See [Defined code only](#defined-code-only) for how much of the database it decodes.
- **Microcode**: searches Hex-Rays intermediate representation.  Catches constants after compiler optimizations (constant folding, strength reduction) that byte search would miss.
- **CTree**: searches the decompiled AST.  Distinguishes between numeric constants, string literals, floating-point literals, object references, and switch case values.
- **Pseudocode Text**: plain substring search in the decompiler output.  Finds variable names, type names, comments, enum members -- anything visible in the pseudocode window.

### Defined code only

By default the instruction operand backend calls `decode_insn` at **every byte
offset** in every segment.  That is deliberately thorough: it finds constants in
bytes IDA never disassembled, in code that starts at an unaligned offset, and in
instructions hidden inside data.  It also decodes a lot of data as if it were
code, so some hits are noise.

Check **Defined code only** in the advanced form (Alt-Shift-B) to walk
`idautils.Heads` and keep only items where `ida_bytes.is_code()` holds.  The
sweep then reports exactly the instructions IDA already knows about, which is
faster and quieter, at the cost of missing anything in undefined bytes.

## Endianness

For ordinary integer and Unicode types, the plugin respects the endianness of
the current processor module (`idaapi.inf_is_be()`). The advanced search form
also allows Little / Big / Both. Timestamp formats carry explicit storage
policies: Unix variants emit both orders and Windows-origin variants use
their conventional little-endian layout.

## Case Sensitivity

All searches default to **case-insensitive** matching.  The advanced search form (Alt-Shift-B) has a **Match case** checkbox (unchecked by default) to opt into exact-case matching.

How each backend handles case insensitivity:

| Backend | Strategy |
|---|---|
| **Byte Search** | Per-bit masking -- ASCII alpha bytes get mask `0xDF` (bit 5 = don't care), so `A` and `a` both match.  For EBCDIC (cp500), both upper and lower variants are generated. |
| **Instruction Operand** | Numbers only -- not affected. |
| **Microcode** | Lower-fold comparison on `mop_t.cstr` strings. |
| **CTree** | Lower-fold comparison on `cot_str` and `cot_obj` names. |
| **Pseudocode Text** | Lower-fold substring matching. |

Transformed output is always matched exactly. Transforms that legitimately
have case variants, such as percent-encoded or hexadecimal text, emit those
variants explicitly.

## Combining Results

A single search answers "where does A occur".  Combining answers the
follow-up: "which functions contain both A and B".

1. Search for the first constant.
2. Search for the second one.
3. Press **Alt-Shift-C**, tick the two searches, and pick how to combine them.

Every search is recorded as it runs, so nothing has to be prepared in advance.
The picker lists the last 32 searches as `#1 0x1234,u32 [Byte search] (57 hits)`;
running several backends at once records one set per backend.  The list is
emptied by **Search > forget search results**, and in any case when the
database is closed.

Hits are grouped by the function containing them.  Hits that no function
contains -- constants in `.rdata`, for instance -- are grouped by their
segment instead and shown as `(.rdata)`, so data references still take part.

| Operation | Keeps a function when it appears |
|---|---|
| In all sets | in every ticked search (the intersection) |
| In any set | in at least one of them |
| In the first set only | in the first ticked search and in none of the others |
| In exactly one set | in precisely one of them |

The result window has one row per function, with a hit count per search and a
total.  Opening a row lists that function's hits, each labelled with the
search that found it.

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| **Alt-B** | Quick byte search (case-insensitive by default) |
| **Alt-Shift-B** | Advanced search (form with backend checkboxes and search options) |
| **Ctrl-B** | Find next occurrence |
| **Ctrl-Shift-B** | Find previous occurrence |
| **Alt-Shift-C** | Combine the results of earlier searches |

## Selection Behavior

- **Small selection** (up to 64 bytes): the selected bytes are converted to a hex query (`xx xx xx,h`).
- **Large selection**: the search range is limited to the selected region.

Selection behavior applies to the quick byte search (Alt-B).

## Architecture

The plugin uses a typed source pipeline with an optional post-representation
transform stage:

```
Frontend (text -> SearchCandidate) -> IR term + SearchMeaning
                                    -> byte representation -> transforms
                                    -> Backend query -> SearchHit
```

Equivalent byte patterns are deduplicated by `(data, mask, strict_mask)`.
Their meanings are merged in deterministic first-seen order, so one result can
report multiple valid interpretations.

Backends are described once, in the `BACKENDS` registry in `idasearch/backend.py`. Each
`BackendSpec` records what the backend accepts, whether it needs Hex-Rays, how
its results are presented, and the function that runs it. The advanced search
form, the selection bitmask, and the dispatch loop are all derived from that
tuple, so none of them has a hardcoded list of backends.

Byte search consumes `Pattern` objects. The other four all consume a single
`TermSet`, which owns the rules for deciding whether an integer, string, or
float found in the database matches what the user typed.

### Modules

| Module | Role |
|---|---|
Everything except the entry point lives in the `idasearch` package. IDA puts
every plugin directory on one flat `sys.path`, and names this ordinary are only
safe inside a package.

| Module | Role |
|---|---|
| `idasearch/model.py` | Shared immutable metadata: `SearchMeaning`, `SearchCandidate`, `SearchBackend`, `SearchHit`, `TermSet` |
| `idasearch/ir.py` | Intermediate representation: `NumberTerm`, `TextTerm`, `BytesTerm`, `FloatTerm`, `RangeTerm` |
| `idasearch/frontend.py` | Parsers that convert user input into typed candidates (`TypeSpec` subclasses) |
| `idasearch/temporal.py` | ISO parsing, timezone interpretations, and timestamp conversions |
| `idasearch/range_patterns.py` | Compact integer and IEEE-754 interval masks |
| `idasearch/transforms.py` | Transform registry and Base64/URL/hex byte transformations |
| `idasearch/backend.py` | The `BACKENDS` registry, byte-pattern emission, and IDA search execution |
| `idasearch/hexrays_compat.py` | Every read of a private Hex-Rays SWIG attribute, in one place |
| `idasearch/parse.py` | Orchestration layer (`PatternLocator`) and public API re-exports |
| `idasearch/combine.py` | Recorded result sets (`ResultRegistry`) and the grouping and set operations behind Alt-Shift-C |
| `ida_search.py` | IDA plugin integration: actions, choosers, keybindings |
| `idasearch/ask_form.py` | IDA Form UI with live preview and backend checkboxes |

`ida_search.py` returns `PLUGIN_KEEP` and deliberately does not set `PLUGIN_FIX`,
so the plugin is loaded and unloaded together with the database. Recorded
search results therefore cannot outlive the IDB they came from, and nothing
has to tag them with the database they belong to.

### Adding a new input type

1. Subclass `TypeSpec` in `idasearch/frontend.py`.
2. Set `name`, `aliases`, `description`, `category`, `rank`.
3. Implement `parse(value: str) -> list[SearchCandidate]`, pairing each IR
   term with a precise `SearchMeaning`.
4. The new class is auto-registered via `TypeSpec.__init_subclass__`.

### Adding a new search backend

1. Write `search_my_thing(query, scope, options)` in `idasearch/backend.py`, yielding
   `SearchHit` objects. Import `idaapi` inside the function, not at module
   level, so the module stays importable outside IDA.
2. Append a `BackendSpec` to `BACKENDS` naming the IR term types it accepts,
   the label and accelerator for its form row, and which `ResultView`
   presents its hits.

That is the whole change. The form grows a checkbox, the bitmask grows a bit,
and the dispatch loop picks the backend up automatically.

### Tests

```
pytest
```

The suite runs outside IDA. `tests/fake_ida.py` installs stand-ins for
`idaapi`, `ida_bytes`, `ida_segment`, `idautils` and `ida_expr` before anything
imports them, so the IDA-facing half of the plugin is exercised too. The fake is not a
mock recorder: `bin_search` does real masked matching over a scripted byte
image, and the Hex-Rays visitors walk `FakeFunction` records describing what
the decompiler would have returned. Tests take the `ida` fixture to get a fresh
database.

| Test module | Covers |
|---|---|
| `test_ir.py` | The IR term nodes |
| `test_frontend.py` | `TypeSpec` parsers and the alias registry |
| `test_byte_backend.py` | Term-to-byte-pattern encoding |
| `test_model.py` | `TermSet` matching rules and the result value objects |
| `test_locator.py` | `PatternLocator` and semantic-backend term selection |
| `test_registry.py` | `BACKENDS` invariants, selection masks, `run_searches` |
| `test_execution.py` | Byte and instruction-operand search against the fake IDB |
| `test_sweep.py` | Shared decompilation, cancellation, failure accounting |
| `test_dispatch.py` | Choosers, action handlers, and the search and combine forms |
| `test_combine.py` | The result registry, function/segment grouping, and the set operations |
| `test_hexrays_compat.py` | The private-SWIG-attribute accessors |
| `test_temporal.py`, `test_formats.py`, `test_ranges.py`, `test_transforms.py` | Timestamps, forensic formats, interval masks, transform pipelines |

## History

### 0.3.0 API break

Version 0.3.0 intentionally replaces the untyped tuple/term pipeline:

- `TypeSpec.parse()` and `PatternLocator.to_candidates()` return
  `SearchCandidate` objects; `PatternLocator.to_ir()` was removed.
- Backend `emit()` methods consume `SearchCandidate` objects.
- `Pattern.source` was replaced by `Pattern.meanings`.
- Search execution functions return `SearchHit` objects instead of backend-
  specific tuples.
- Result consumers should use `hit.ea`, `hit.backend`,
  `hit.display_meanings()`, `hit.detail`, `hit.length`, and
  `hit.line_number`.

### 0.4.0 forensic formats

Version 0.4.0 adds strict network sources, broad timestamp conversion,
compressed raw timestamp ranges, and post-representation transform pipelines.
Existing untransformed 0.3 queries retain their behavior.

### Latest addition: IDC constants

The `idc` input type resolves a bare IDC constant or database symbol to its
value, which can then be searched across the available backends.

## License

MIT
