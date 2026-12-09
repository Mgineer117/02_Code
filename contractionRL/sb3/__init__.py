__all__ = ["CVSTEMLQR", "C3M", "NCMCLFQP"]


def __getattr__(name):
    if name == "C3M":
        from .policy.c3m_policy import C3M

        return C3M
    if name == "CVSTEMLQR":
        from .policy.cvstemlqr_policy import CVSTEMLQR

        return CVSTEMLQR
    if name == "NCMCLFQP":
        from .policy.ncm_clf_qp_policy import NCMCLFQP

        return NCMCLFQP
    raise AttributeError(name)
