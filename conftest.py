"""Pytest bootstrap.

Its mere presence at the project root puts that root on ``sys.path`` so tests can
``import common``, ``import preprocessing`` etc. without an editable install.
"""
