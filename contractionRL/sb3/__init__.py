__all__ = ["CVSTEMLQR"]


def __getattr__(name):
    if name == "CVSTEMLQR":
        from .policy.cvstemlqr_policy import CVSTEMLQR

        return CVSTEMLQR
    raise AttributeError(name)
