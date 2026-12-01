"""Controlling a RayCrafter design from outside the window: for scripts and AI agents.

``DesignTools`` (``raycrafter.control.tools``) holds every operation as a plain method on an
``OpticalModel`` that returns JSON-friendly dictionaries. ``raycrafter.control.link`` carries
those calls to an open RayCrafter window. The Python ``Bench`` (``raycrafter.api``), the window
and the MCP server (``raycrafter.mcp_server``) all use them. Neither Qt nor the MCP library is
needed.
"""
