"""botcheckup: a checkup for the AI agent you wrote.

    import botcheckup

    report = botcheckup.check("my_agent/")
    print(report)               # the same text as the command
    report.findings             # a list of Finding
    report.healthy              # True when nothing needs fixing

It reads your code. It never runs it, sends it anywhere or calls an AI model.
"""

from __future__ import annotations

from . import _across as _across  # these forty-four add their checks to the others
from . import _again as _again
from . import _around as _around
from . import _as_text as _as_text
from . import _bots as _bots
from . import _classes as _classes
from . import _clients as _clients
from . import _data as _data
from . import _documents as _documents
from . import _emoji as _emoji
from . import _everyday as _everyday
from . import _exact as _exact
from . import _files as _files
from . import _functions as _functions
from . import _gaps as _gaps
from . import _gone as _gone
from . import _kit_tools as _kit_tools
from . import _kits as _kits
from . import _letters as _letters
from . import _limits as _limits
from . import _links as _links
from . import _mcp as _mcp
from . import _messages as _messages
from . import _mixups as _mixups
from . import _moved as _moved
from . import _often as _often
from . import _paid as _paid
from . import _pictures as _pictures
from . import _prompts as _prompts
from . import _reasoning as _reasoning
from . import _requests as _requests
from . import _saved_chats as _saved_chats
from . import _schemas as _schemas
from . import _services as _services
from . import _slips as _slips
from . import _streams as _streams
from . import _timing as _timing
from . import _tool_steps as _tool_steps
from . import _typos as _typos
from . import _unread as _unread
from . import _values as _values
from . import _waiting as _waiting
from . import _wanted as _wanted
from . import _webapps as _webapps
from ._report import Report, check, check_source
from ._rules import Finding

__version__ = "0.2.0"
__all__ = ["Finding", "Report", "check", "check_source"]
