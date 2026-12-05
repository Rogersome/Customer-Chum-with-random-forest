"""One playbook per regime. UNKNOWN and FREE FALL never open trades."""
from ..regime import CALM, FREE_FALL, NERVOUS, RANGING, UNKNOWN
from . import calm, free_fall, nervous, ranging

PLAYBOOK = {
    CALM: calm.plan_entry,
    RANGING: ranging.plan_entry,
    NERVOUS: nervous.plan_entry,
    FREE_FALL: free_fall.plan_entry,
    UNKNOWN: free_fall.plan_entry,
}
