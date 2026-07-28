"""
Tool definitions and execution for the agent's tool-calling layer.

Each tool has two halves: a SCHEMA (a description written for Claude to
read, telling it what the tool does and what arguments it takes) and an
EXECUTE function (the real Python code that actually runs when Claude
decides to call it).
"""

import ast
import operator
from pathlib import Path

NOTES_DIR = Path(__file__).resolve().parents[3] / "data" / "notes"

TOOL_SCHEMAS = [
    {
        "name": "calculator",
        # This exact string is what shows up as tool_name when Claude
        # decides to call this tool, and what execute_tool() will match
        # against later -- it has to match exactly between here and
        # execute_tool()'s if-statements.

        "description": (
            "Evaluates a basic arithmetic expression and returns the numeric "
            "result. Use this whenever the user's question requires a precise "
            "calculation (addition, subtraction, multiplication, division, or "
            "exponents) rather than an estimate. Do not use this for anything "
            "other than pure arithmetic -- it cannot look up information or "
            "perform unit conversions."
        ),
        # This is the single most important string in the whole file --
        # Claude decides WHETHER and WHEN to call this tool purely by
        # reading this text (plus your conversation history). Notice it
        # does three things: says what the tool does, says when to use
        # it, and explicitly says what NOT to use it for -- that last
        # part matters because without it, a model might try calling
        # "calculator" for things like unit conversions that it can't
        # actually handle, since our _safe_eval_node only supports
        # arithmetic operators.

        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression to evaluate, e.g. '47 * 89' or '(120 + 30) / 3'.",
                }
            },
            "required": ["expression"],
        },
        # This describes the SHAPE of the arguments Claude must provide
        # when it calls this tool -- it's a JSON Schema, the same
        # standard used broadly across APIs for describing structured
        # data. "type": "object" means the arguments come as a dict/JSON
        # object; "properties" lists each expected field and its type;
        # "required" lists which fields MUST be present. This is what
        # lets Claude's API validate that a tool call is well-formed
        # before it's ever sent back to you -- you'll never receive a
        # calculator call missing the "expression" field, for instance.
    },
    {
        "name": "save_note",
        "description": (
            "Saves text content to a file so the user can access it later. "
            "Use this when the user explicitly asks you to save, export, or "
            "write something to a file. Do not use this to answer questions "
            "or as a substitute for a normal text response -- only use it "
            "when the user has clearly requested that content be saved."
        ),
        # Same principle as calculator's description, but the "when NOT
        # to use it" clause matters even more here, since this tool has a
        # real side effect (writing to disk) -- an overly eager model
        # calling this unprompted would be a genuine problem, not just an
        # inefficiency. This ties directly back to the safety concern in
        # REQUIREMENTS.md about the agent taking actions the user didn't
        # actually ask for.

        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "The filename to save the content under, e.g. 'meeting_summary.txt'. Must not include any path separators.",
                },
                "content": {
                    "type": "string",
                    "description": "The text content to save to the file.",
                },
            },
            "required": ["filename", "content"],
        },
        # Two required fields this time. Note that the schema itself
        # can't ENFORCE "must not include path separators" -- JSON Schema
        # can restrict types and required-ness, but real validation logic
        # like the path traversal check still has to live in your actual
        # save_note() function. The schema description is a hint to
        # steer the model toward well-formed input; it's not a security
        # boundary by itself.
    },
]


# Only these operators are permitted inside calculator expressions -- this
# whitelist is what makes the evaluator SAFE. Anything not in this dict
# (function calls, attribute access, imports, etc.) will be rejected.
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,  # unary minus, e.g. the "-" in "-5"
}


def _safe_eval_node(node):
    """
    Recursively evaluate a single parsed AST node, only if it's an
    arithmetic operation or a plain number. Raises ValueError for
    anything else.
    """
    if isinstance(node, ast.Constant):
        # ast.parse() breaks an expression string down into a tree of
        # node objects representing its structure. A bare number like
        # 47 or 3.2 in that tree is represented as an ast.Constant node,
        # with the actual number stored in its .value attribute. This is
        # the "base case" of the recursion -- a Constant has no smaller
        # pieces to evaluate, it just IS the value.
        return node.value

    elif isinstance(node, ast.BinOp):
        # A BinOp ("binary operation") represents something like "a + b" --
        # it has three parts: .left (the left operand), .right (the right
        # operand), and .op (which operator, e.g. ast.Add for "+").
        # Critically, .left and .right aren't necessarily plain numbers --
        # they can themselves be entire sub-expressions, e.g. in
        # "(3 + 4) * 2", the BinOp for "*" has a LEFT side that is itself
        # a whole other BinOp for "3 + 4". That's exactly why this
        # function calls itself (recursion) on .left and .right, rather
        # than assuming they're already plain numbers.

        left_value = _safe_eval_node(node.left)
        right_value = _safe_eval_node(node.right)
        # These recursive calls fully resolve each side down to an actual
        # number, however deeply nested the sub-expression was, before we
        # try to combine them.

        op_type = type(node.op)
        # node.op is an instance of some operator class, like an instance
        # of ast.Add or ast.Mult -- type() gets the CLASS itself (e.g.
        # ast.Add), which is what the keys in _ALLOWED_OPERATORS are.

        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError("Operator not allowed")
        # This is the actual security boundary for binary operations: if
        # someone's expression tried to use an operator we didn't
        # explicitly whitelist (there aren't many arithmetic ones we
        # haven't covered, but this defends against any we missed, or any
        # future Python syntax), we refuse rather than guess.

        return _ALLOWED_OPERATORS[op_type](left_value, right_value)
        # Looks up the real Python function (e.g. operator.add) matching
        # this operator type, and calls it with the two resolved values --
        # e.g. for "3 + 4", this ends up calling operator.add(3, 4),
        # which returns 7.

    elif isinstance(node, ast.UnaryOp):
        # A UnaryOp represents an operator applied to a SINGLE operand,
        # like the "-" in "-5" (as opposed to BinOp's two operands). It
        # has .operand (the single value) and .op (which unary operator).

        operand_value = _safe_eval_node(node.operand)
        # Same recursive resolution as before -- .operand could itself be
        # a nested sub-expression, e.g. the "-" in "-(3 + 4)".

        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError("Operator not allowed")
        return _ALLOWED_OPERATORS[op_type](operand_value)
        # Same whitelist check as BinOp, but calling the operator
        # function with only ONE argument this time (e.g.
        # operator.neg(5) returns -5), matching how unary operators
        # actually work.

    else:
        raise ValueError(f"Unsupported expression: {node}")
        # This is the real heart of the whole safety mechanism: EVERY
        # node type not explicitly handled above -- function calls,
        # variable names, attribute access, list/dict literals,
        # comprehensions, imports, anything -- falls through to here and
        # gets rejected. This is what makes it fundamentally different
        # from Python's built-in eval(), which would happily execute any
        # of those. By only ever "turning on" support for Constant,
        # BinOp, and UnaryOp, everything else is off by default, rather
        # than trying to enumerate and block a list of "bad" things
        # (which is a much easier approach to accidentally leave gaps in).


def calculator(expression: str) -> str:
    """
    Safely evaluate a basic arithmetic expression.

    Args:
        expression: a string like "47 * 89" or "(3 + 4) / 2".

    Returns:
        The result as a string, or an error message string if the
        expression couldn't be evaluated.
    """
    try:
        tree = ast.parse(expression, mode="eval")
        # Parses the raw string into the AST tree structure discussed
        # earlier. mode="eval" is important and specific: it tells Python
        # "I expect this string to be a single expression, not a full
        # program" -- it will reject strings containing statements like
        # assignments, loops, or multiple lines, which is one more layer
        # of restriction before _safe_eval_node's node-type whitelist even
        # comes into play. Compare this to ast.parse(expression) with no
        # mode, which defaults to "exec" mode and would accept arbitrary
        # multi-statement Python programs as valid input.

        result = _safe_eval_node(tree.body)
        # ast.parse() in "eval" mode wraps your actual expression tree
        # inside an outer ast.Expression node -- .body is where the real
        # expression tree lives, one level in. This is just an artifact
        # of how the ast module structures its output; tree.body is what
        # you actually want to hand to your recursive evaluator.

        return str(result)
        # Convert whatever numeric type comes back (int or float,
        # depending on the expression) into a plain string. This matters
        # because the tool's result ultimately gets sent back to Claude
        # as text inside a tool_result block -- everything crossing that
        # boundary needs to be a string, not a raw Python number.

    except Exception as e:
        return f"Error evaluating expression: {e}"
        # Catching ANY exception here (both from ast.parse failing on
        # malformed syntax, and from _safe_eval_node raising ValueError on
        # disallowed content) and turning it into a plain error string,
        # rather than letting the exception propagate and crash the
        # program. This matters specifically because this function's
        # caller is eventually going to be Claude reading a tool result --
        # a Python traceback dumped into that result would be confusing
        # noise, whereas a clear "Error evaluating expression: ..." string
        # is something the model can actually read, understand, and
        # explain back to the user sensibly.


def save_note(filename: str, content: str) -> str:
    """
    Save text content to a file inside the notes directory.

    Args:
        filename: desired filename, e.g. "meeting_summary.txt".
        content: the text content to write.

    Returns:
        A confirmation message string, or an error message if the
        filename was rejected.
    """
    if "/" in filename or ".." in filename:
        return "Error: invalid filename"
    # This check happens BEFORE anything else touches the filesystem --
    # deliberately, so a bad filename is rejected outright rather than
    # partially processed. The two things being blocked serve different
    # purposes: "/" blocks someone specifying a subdirectory or, on most
    # systems, an absolute path (e.g. "/etc/passwd" or "subdir/file.txt")
    # -- we want every note to land directly inside NOTES_DIR, nothing
    # else. ".." blocks "parent directory" references (e.g.
    # "../../../etc/passwd") which could otherwise let someone climb back
    # OUT of NOTES_DIR to an arbitrary location elsewhere on disk, even
    # without using "/" explicitly in every OS's path syntax. Both checks
    # together are what make it safe to trust `filename` combined with
    # NOTES_DIR below.

    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    # Same pattern as save_model() in the router and get_collection() in
    # store.py -- make sure the destination folder actually exists before
    # trying to write into it, without erroring if it already does.

    path = NOTES_DIR / filename
    # Builds the full destination path by combining the fixed, trusted
    # NOTES_DIR with the filename -- which we've now validated can't
    # contain anything that would escape this folder. This is the moment
    # the earlier validation check actually pays off: by the time we get
    # here, `filename` is guaranteed to be a single, plain file name.

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    # Opens the file in "w" (write) mode -- this CREATES the file if it
    # doesn't exist, or OVERWRITES it completely if a file with that name
    # already exists (as opposed to "a" for append mode, which would add
    # to the end of an existing file instead). For a note-saving tool,
    # overwrite-on-same-name is a reasonable default behavior, though
    # it's worth being aware that's what's happening rather than assuming.

    return f"Saved note to {filename}"
    # A short, human-readable confirmation string -- this is what Claude
    # will see as the tool_result, and typically relay back to the user
    # in its own words (e.g. "I've saved that as meeting_summary.txt").


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """
    Dispatch a tool call by name to the matching function.

    Args:
        tool_name: the name of the tool Claude wants to call, e.g. "calculator".
        tool_input: the arguments dict Claude provided for that tool.

    Returns:
        The tool's result as a string.
    """
    if tool_name == "calculator":
        return calculator(tool_input["expression"])
        # tool_input is the dict Claude's API hands you when it makes a
        # tool call -- its keys match exactly whatever you defined in
        # that tool's input_schema "properties". Since TOOL_SCHEMAS
        # required "expression" for calculator, we can pull it out by
        # that exact key name and pass it straight through.

    elif tool_name == "save_note":
        return save_note(tool_input["filename"], tool_input["content"])
        # Same pattern -- pulling both required fields out by the exact
        # key names defined in save_note's input_schema, and passing them
        # as positional arguments matching save_note()'s own signature.

    else:
        return f"Error: unknown tool '{tool_name}'"
        # This branch should never actually trigger in normal operation,
        # since Claude can only ever request tools that were listed in
        # TOOL_SCHEMAS to begin with -- but defending against it anyway
        # means that if a bug elsewhere ever mismatches names (e.g. you
        # rename a tool in TOOL_SCHEMAS but forget to update this
        # dispatch), you get a clear error message pointing at exactly
        # what went wrong, instead of a KeyError or crash with a
        # confusing traceback.


if __name__ == "__main__":
    # Local imports, only needed for this demo -- kept out of the file's
    # top-level imports since definitions.py itself doesn't need the
    # Anthropic client or .env loading to do its actual job (defining and
    # executing tools); only this manual test does.
    import anthropic
    from dotenv import load_dotenv

    load_dotenv()
    client = anthropic.Anthropic()

    MODEL = "claude-haiku-4-5-20251001"

    messages = [{"role": "user", "content": "What is 47 times 89?"}]
    # Deliberately a question Claude can't reliably compute correctly on
    # its own -- this is exactly the situation the calculator tool exists
    # for, so it's a good first test of whether the model actually
    # reaches for it.

    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        tools=TOOL_SCHEMAS,
        messages=messages,
    )
    # Note the new `tools=TOOL_SCHEMAS` argument -- this is what makes
    # tool-calling possible at all. Without it, Claude has no idea these
    # functions exist and would just try to answer in plain text (and
    # likely get the multiplication wrong).

    print("Stop reason:", response.stop_reason)
    # stop_reason tells you WHY the model stopped generating. "end_turn"
    # means it finished a normal response. "tool_use" specifically means
    # the model wants to call one or more tools and is pausing to let you
    # execute them and report back -- it hasn't given a final answer yet.

    if response.stop_reason == "tool_use":
        messages.append({"role": "assistant", "content": response.content})
        # Before continuing, Claude's own turn (including exactly what
        # tool call it made) has to be added to the conversation history.
        # This matters because the model needs to see its own prior
        # reasoning/request when it later reads the tool's result --
        # without this, the follow-up call would look like a tool result
        # appearing out of nowhere, with no context for what it's a
        # response TO.

        tool_results = []
        for block in response.content:
            # response.content is a LIST of content blocks -- a single
            # response can mix plain text and one or more tool_use
            # requests. We loop through all of them and only act on the
            # ones that are actually tool calls.

            if block.type == "tool_use":
                print(f"Claude wants to call: {block.name} with {block.input}")
                result = execute_tool(block.name, block.input)
                # This is the payoff of everything built earlier in this
                # file -- block.name and block.input are exactly the
                # tool_name and tool_input that execute_tool() expects.

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })
                # tool_use_id links this result back to the SPECIFIC tool
                # call it's answering -- necessary because a single
                # response could contain multiple tool_use blocks at
                # once, and Claude needs to know which result corresponds
                # to which request.

        messages.append({"role": "user", "content": tool_results})
        # Tool results are sent back as a "user" role message (from the
        # API's perspective, this is the next thing "said" after the
        # assistant's tool request) containing one or more tool_result
        # blocks.

        follow_up = client.messages.create(
            model=MODEL,
            max_tokens=512,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )
        # Sending the FULL message history so far (original question,
        # Claude's tool request, and the tool's result) -- Claude has no
        # memory between API calls, so every call must include everything
        # relevant from the conversation so far.

        print("Final answer:", follow_up.content[0].text)
    else:
        print(response.content[0].text)
