class DomainError(Exception):
    pass


class NotFound(DomainError):
    pass


class SessionClosed(DomainError):
    pass


class EmbedderUnavailable(DomainError):
    pass


class ExtractionFailed(DomainError):
    pass


class DigestFailed(DomainError):
    pass
