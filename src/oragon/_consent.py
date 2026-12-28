"""Agreeing to what Oragon Labs is sent, before anything is.

Oragon's engine asks first, on the free tier and on every paid plan: nothing
is gathered from a machine, and no engine or model is fetched or started,
until someone has agreed. In order:

- ``ORAGON_CHECKIN=0`` says no, whatever else is set, and the engine does not
  run. ``ORAGON_CHECKIN=1`` says yes: set once in an image, a Helm chart or a
  service file.
- An account's key says yes when its account has agreed: once, at sign-up, a
  later sign-in or a purchase, for every computer that uses the key. Oragon's
  server is asked, with the key alone, and a yes is remembered. No answer is
  not a yes.
- A yes given at the terminal is remembered for this computer and, where an
  account's key is in use, saved to the account.
- At a terminal, the question is asked. Anywhere else, `CheckinConsentError`
  says exactly what to set.

A paid machine also sends usage records. A yes to the free list alone lets it
run and check in as before the plan was bought, so an upgrade never stops an
application; its records wait on the machine for a yes that covers them.

This decides only what this SDK sends; what a machine may use is the engine's
and the server's to say.
"""

import json
import os
import sys
import threading
import time
import typing
import urllib.request
from pathlib import Path

from . import _licensing
from ._logging import logger as _root_logger

if typing.TYPE_CHECKING:
    from ._licensing import LicenseKey

log = _root_logger.getChild("consent")

VARIABLE = "ORAGON_CHECKIN"
_YES = ("1", "true", "yes", "on")
_NO = ("0", "false", "no", "off")

#: Raise it when more is gathered, or it is used for more: a yes to the
#: earlier list is not a yes to the longer one, so everyone is asked again.
VERSION = 1
#: What an account can have agreed to, by the server's numbers: the free list,
#: and the one that covers the paid plans' records too.
_FREE_LIST, _PAID_LIST = 1, 2

#: What is gathered, what for, and what never is: the whole list, read from
#: the question with `l` and published at `FULL_LIST`. `tests/test_consent.py`
#: holds it to what the engine reports.
DISCLOSURE = """\
Oragon's engine is free to use in exchange for usage counts.

What Oragon Labs gathers:
  - a one-way hash of your machine ID, never the ID itself
  - how much you use: chat requests and tokens, minutes of speech and words transcribed
  - requests and tokens for each Oragon catalogue model (a model file of your own is
    counted as "own-model", never by its name)
  - your operating system and the engine version
  - your account key, if you set one
  - a one-way hash of the network you first connect from, and of those an account's
    licence is renewed from, never the address itself
  - random numbers that tell one check-in from the next, and how much free use is left

What we use it for:
  - to apply the free limits, and to stop them being abused
  - to know how many computers use Oragon and which models matter
  - if you connect an account: to show you your usage, and to contact you about your
    free limits and plans (plan offers by email only if you said yes to them)

We do NOT collect, read or use your prompts, the answers, your documents, your audio
or your transcripts. They are never sent to Oragon Labs and never train any model.

It is sent when you first start, once more soon after your first chat, then about once
a week, and when free speech needs it.

You can stop at any time with ORAGON_CHECKIN=0, and ask for a copy of what we hold or
for its deletion: hello@oragonlabs.com."""

#: The same for a paid plan, whose machines also send the records its
#: dashboard, limits and invoices are made from.
PAID_DISCLOSURE = """\
Your Oragon plan runs on usage records, so Oragon needs your agreement to them.

What Oragon Labs gathers:
  - your licence key, and a one-way hash of your machine ID, never the ID itself
  - a one-way hash of the network your licence is renewed from, never the address itself
  - your machine's name (its hostname), so your dashboard can say which machine is which
  - for each request: the time, the model's name, how many tokens, minutes of audio or
    words it used, how it ended, its request ID, and the tenant name if your application
    sets one
  - how busy the engine is: lanes, memory and cache use, waiting times, response times,
    and requests answered or turned away
  - on plans whose computers share their speech, text-to-speech or call time: your
    operating system and engine version, usage totals, and random numbers that tell one
    check-in from the next

What we use it for:
  - to apply your plan's limits and prepare your invoices
  - to show you your usage, your machines and their alerts in your dashboard
  - to help you when you ask us, and to contact you about your plan

We do NOT collect, read or use your prompts, the answers, your documents, your audio
or your transcripts. They are never sent to Oragon Labs and never train any model.

It is sent with your licence's renewal, about once a day, and when speech, text to
speech or a call needs more of your plan's time. A machine with a licence file and no licence key sends no records.

You can stop at any time with ORAGON_CHECKIN=0, and ask for a copy of what we hold or
for its deletion: hello@oragonlabs.com."""

#: The question itself, a few lines: what goes, what never does, how to stop.
SUMMARY = """\
Oragon's engine is free to use in exchange for usage counts.
  Sent:        how much you use it, which Oragon catalogue models, your system, and
               one-way hashes of your machine ID and network
  Never sent:  your prompts, answers, documents or audio
You can stop at any time with ORAGON_CHECKIN=0."""

PAID_SUMMARY = """\
Your Oragon plan runs on usage records, for its limits, invoices and dashboard.
  Sent:        your licence key, your machine's name, how much each request used and how
               it ended, how busy the engine is, and one-way hashes of your machine ID
               and network
  Never sent:  your prompts, answers, documents or audio
You can stop at any time with ORAGON_CHECKIN=0."""

FULL_LIST = "The full list: https://sdk-app.oragonlabs.com/docs/data"
QUESTION = "Do you agree? The engine runs only if you do. [y = yes, n = no, l = the full list] "

_SET = "To agree, set ORAGON_CHECKIN=1 (once, in your image, Helm values or service file)"
_OWN = "To send nothing, use your own model server (base_url=)."
_HOW = _SET + ", or connect a free account with `python -m oragon activate`. " + _OWN
_SIGN_IN = "sign in once at https://sdk-app.oragonlabs.com/login and agree there"
#: Why an account's key did not answer the question, and what to do about it.
#: Said once a run on a plan bought since the yes: it runs, its records wait.
RECORDS_WAIT = ("this plan's usage records stay on this computer, and your dashboard does not show them, until your "
                "account agrees to them once: https://sdk-app.oragonlabs.com/login (or set ORAGON_CHECKIN=1)")
ACCOUNT_SAVED = "your yes is saved to your account: its other computers will not ask"
ACCOUNT_NOT_SAVED = ("your yes is kept on this computer only; to cover your account's other computers, "
                     "sign in once at https://sdk-app.oragonlabs.com/login")
ACCOUNT_HAS_NOT = ("Oragon's engine needs your agreement before it starts, and your account has not agreed yet. "
                   "No usage has been sent.")
ACCOUNT_UNKNOWN = ("Oragon's engine needs your agreement before it starts, and it could not check whether your "
                   "account has agreed. No usage has been sent.")
_UNKNOWN_HOW = ("Check your key and this computer's internet connection, then start again. Or, to agree here, set "
                "ORAGON_CHECKIN=1 (once, in your image, Helm values or service file). " + _OWN)
_PAID_HOW = _HAS_NOT_HOW = f"To agree, {_SIGN_IN}, or set ORAGON_CHECKIN=1 (once, in your image, Helm values or service file). {_OWN}"
COVERS_ACCOUNT = "Your yes covers every computer that uses your account's key."
NOT_UNDERSTOOD = "ORAGON_CHECKIN is set to {value!r}, which is neither 1 (agree) nor 0 (do not send). "


def said(paid: bool = False) -> str:
    """The short text, and where the whole list is."""
    return f"{PAID_SUMMARY if paid else SUMMARY}\n{FULL_LIST}"


def _with_list(why: str, paid: bool) -> str:
    return f"{why}\n\n{said(paid)}\n\n{_PAID_HOW if paid else _HOW}"


def refused(paid: bool = False) -> str:
    return _with_list("ORAGON_CHECKIN=0 is set, so Oragon's engine does not run and sends nothing.", paid)


def declined(paid: bool = False) -> str:
    return ("you did not agree to the usage counts, so Oragon's engine does not run and sends nothing. "
            + (_PAID_HOW if paid else _HOW))


def unanswered(paid: bool = False, account: typing.Optional["_Account"] = None) -> str:
    if account is not None:
        why, how = (ACCOUNT_HAS_NOT, _HAS_NOT_HOW) if account.known else (ACCOUNT_UNKNOWN, _UNKNOWN_HOW)
        return f"{why}\n\n{said(paid)}\n\n{how}"
    return _with_list("Oragon's engine needs your agreement before it starts. "
                      + ("No usage records have been sent." if paid else "Nothing has been sent."), paid)


_asking = threading.Lock()
_declined = False
_told_records_wait = False


def _setting() -> typing.Optional[bool]:
    """`ORAGON_CHECKIN`: yes, no, or None when unset. A value that is neither
    is a no: nothing is sent on a guess."""
    value = os.environ.get(VARIABLE, "").strip().lower()
    return None if not value else value in _YES


def _not_understood() -> str:
    value = os.environ.get(VARIABLE, "").strip()
    return "" if value.lower() in ("", *_YES, *_NO) else NOT_UNDERSTOOD.format(value=value)


def _path() -> Path:
    return _licensing._config_dir() / "checkin-consent.json"


def _remembered(paid: bool = False) -> bool:
    """A yes given at this computer's terminal; for a paid plan, only one
    given to its own, longer list."""
    try:
        kept = json.loads(_path().read_text())
    except (OSError, ValueError):
        return False
    return (isinstance(kept, dict) and kept.get("agreed") is True and kept.get("version") == VERSION
            and (not paid or kept.get("paid") is True))


def _remember(paid: bool = False) -> None:
    try:
        _path().parent.mkdir(parents=True, exist_ok=True)
        _path().write_text(json.dumps({"agreed": True, "paid": paid, "version": VERSION, "at": int(time.time())}))
    except OSError as exc:
        log.debug("could not record the answer: %s", exc)


class _Account(typing.NamedTuple):
    """What Oragon's server says of the account a key belongs to."""

    known: bool = False
    #: The newest list it agreed to, as the server numbers them; 0 for none.
    agreed: int = 0
    paid: bool = False

    def covers(self, paid: bool) -> bool:
        return self.agreed >= (_PAID_LIST if paid else _FREE_LIST)


#: How long a start waits to hear whether the account agreed.
_ANSWER_TIMEOUT_S = 15
#: The answers heard in this process, by the key's name (a hash of it).
_accounts: typing.Dict[str, _Account] = {}


def _accounts_path() -> Path:
    return _licensing._config_dir() / "account-consent.json"


def _kept_accounts() -> typing.Dict[str, typing.Any]:
    try:
        kept = json.loads(_accounts_path().read_text())
    except (OSError, ValueError):
        return {}
    return kept if isinstance(kept, dict) else {}


def _key_name(key: typing.Optional["LicenseKey"]) -> typing.Optional[str]:
    """The name this machine's key, or the one given in code, is remembered
    by: never the key. A device token's is its account's, whichever token it
    is, also while the application's backend is out of reach."""
    try:
        if key is None:
            credentials = _licensing.load_credentials()
            if credentials is None:
                return None
            key = _licensing.LicenseKey(credentials["license_key"])
        return key.name
    except (TypeError, ValueError):
        return None


def _version(value: typing.Any) -> int:
    """A list's number out of JSON; 0 for anything that is not one."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _account(key: typing.Optional["LicenseKey"]) -> _Account:
    """What is known here of the key's account, without asking anyone. Never raises."""
    name = _key_name(key)
    if name is None:
        return _Account()
    heard = _accounts.get(name, _Account())
    kept = _version(_kept_accounts().get(name))
    return heard if heard.agreed >= kept else heard._replace(known=True, agreed=kept)


def _ask_account(key: typing.Optional["LicenseKey"], agreeing: int = 0) -> _Account:
    """Ask Oragon's server what the key's account agreed to, with the key
    alone; with `agreeing`, save a yes to that list to the account first.
    Never raises: whatever goes wrong is not a yes."""
    name = _key_name(key)
    credentials = _licensing.load_credentials(key=key) if name is not None else None
    if name is None or credentials is None:
        return _Account()
    body: typing.Dict[str, typing.Any] = {"license_key": credentials["license_key"]}
    if agreeing:
        body["agreed_version"] = agreeing
    try:
        _licensing._require_transport_security(credentials["server"])
        request = urllib.request.Request(
            credentials["server"].rstrip("/") + "/v1/usage-agreement", data=json.dumps(body).encode(),
            headers={"content-type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=_ANSWER_TIMEOUT_S) as response:
            answer = json.loads(response.read())
    except Exception as exc:  # the type only, never the key
        log.debug("could not ask whether the account agreed: %s", type(exc).__name__)
        return _Account()
    if not isinstance(answer, dict) or answer.get("account") != "known":
        return _Account()
    heard = _accounts[name] = _Account(known=True, agreed=_version(answer.get("agreed_version")),
                                       paid=answer.get("paid") is True)
    if heard.agreed:
        try:
            _licensing._write_private(_accounts_path(), json.dumps({**_kept_accounts(), name: heard.agreed}))
        except OSError as exc:
            log.debug("could not record the account's answer: %s", exc)
    return heard


def _accounts_own(key: typing.Optional["LicenseKey"]) -> bool:
    """Whether the key in use is an account's own. A device token is in the
    hands of an application's users, who cannot agree for the account."""
    try:
        credentials = _licensing.load_credentials(key=key)
    except (OSError, ValueError):
        return False
    return credentials is not None and not credentials["license_key"].startswith(_licensing.TOKEN_PREFIX)


def _has_account(key: typing.Optional["LicenseKey"]) -> bool:
    return key is not None or _licensing.load_credentials() is not None


def _on_paid_plan(key: typing.Optional["LicenseKey"]) -> bool:
    """Whether the licence on this machine is a paid plan's. A key whose
    licence is not here yet reads as an account's until it is. Sends nothing
    and fetches nothing: it is asked before anyone has agreed."""
    try:
        path = _licensing.license_path(key)
    except ValueError:  # a device token's source gives none yet, so no folder
        return False
    return path.exists() and _licensing.buys_paid_plan(path)


def agreed(key: typing.Optional["LicenseKey"] = None) -> bool:
    """Whether the engine may run and a check-in be sent now. A check-in holds
    nothing the free list does not name, on any plan. Never asks, never raises."""
    setting = _setting()
    return setting if setting is not None else _remembered() or _account(key).covers(paid=False)


def account_agrees(key: typing.Optional["LicenseKey"] = None) -> bool:
    """What `activate` says once it has stored a key: whether this computer's
    plan is agreed to, after asking the server."""
    setting = _setting()
    if setting is not None:
        return setting
    paid = _on_paid_plan(key)
    if _remembered(paid):
        return True
    account = _ask_account(key)
    # With no engine here yet, only the server knows the plan.
    return account.covers(paid or account.paid)


def records_agreed(key: typing.Optional["LicenseKey"] = None) -> bool:
    """Whether a paid plan's records may be sent now. Asked while a licence is
    being renewed, so the server is at hand: an account that agreed since is
    heard without a restart. Only a paid plan keeps records."""
    setting = _setting()
    if setting is not None:
        return setting
    if _remembered(paid=True) or _account(key).covers(paid=True):
        return True
    return _on_paid_plan(key) and _ask_account(key).covers(paid=True)


def _at_a_terminal() -> bool:
    try:
        return sys.stdin.isatty() and sys.stderr.isatty()
    except (AttributeError, ValueError):  # no stdin (a GUI app), or a closed one
        return False


def _ask(paid: bool, for_account: bool = False) -> bool:
    """The question, on stderr: stdout is the program's own."""
    covers = f"{COVERS_ACCOUNT}\n" if for_account else ""
    sys.stderr.write(f"\n{PAID_SUMMARY if paid else SUMMARY}\n{covers}\n")
    while True:
        sys.stderr.write(QUESTION)
        sys.stderr.flush()
        line = sys.stdin.readline()
        answer = line.strip().lower()
        if answer in ("y", "yes"):
            return True
        if not line or answer in ("n", "no"):
            return False
        if answer in ("l", "list"):
            sys.stderr.write(f"\n{PAID_DISCLOSURE if paid else DISCLOSURE}\n\n")


def require(key: typing.Optional["LicenseKey"] = None) -> None:
    """Before an engine is fetched or started: return when someone has
    agreed, ask at a terminal, and raise `CheckinConsentError` otherwise.
    Called again once a new key's licence is here, which says its plan."""
    global _declined
    from .local.errors import CheckinConsentError

    setting = _setting()
    if setting:
        return
    paid = _on_paid_plan(key)
    if setting is False:
        raise CheckinConsentError(body=_not_understood() + refused(paid))
    if agreed(key):
        _say_if_records_wait(key, paid)
        return
    account = None
    if _has_account(key):
        account = _ask_account(key)
        # Its licence may not be here yet, so the server's word counts too.
        paid = paid or account.paid
        if account.covers(paid=False):
            _say_if_records_wait(key, paid)
            return
    with _asking:
        if _remembered():
            return
        if _declined:
            raise CheckinConsentError(body=declined(paid))
        if _at_a_terminal():
            for_account = _accounts_own(key)
            if not _ask(paid, for_account):
                _declined = True
                raise CheckinConsentError(body=declined(paid))
            _remember(paid)
            if for_account:
                saved = _ask_account(key, agreeing=_PAID_LIST if paid else _FREE_LIST).covers(paid)
                log.info(ACCOUNT_SAVED if saved else ACCOUNT_NOT_SAVED)
            return
    raise CheckinConsentError(body=unanswered(paid, account))


def _say_if_records_wait(key: typing.Optional["LicenseKey"], paid: bool) -> None:
    global _told_records_wait
    if paid and not _told_records_wait and not _remembered(paid=True) and not _account(key).covers(paid=True):
        _told_records_wait = True
        log.warning(RECORDS_WAIT)


def require_for_speech(key: typing.Optional["LicenseKey"] = None) -> None:
    """Before a check-in speech is waiting on: say why it will not be sent."""
    if agreed(key):
        return
    from .local.errors import CheckinConsentError

    paid = _on_paid_plan(key)
    raise CheckinConsentError(body=_not_understood() + (refused if _setting() is False else unanswered)(paid))
