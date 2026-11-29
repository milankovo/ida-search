"""Everything the plugin is, except the entry point IDA loads.

IDA imports an entry point into its own ``__plugins__*`` module but also puts
every plugin directory on one flat ``sys.path``, so a sibling imported by bare
name would be a top-level module that every other plugin can collide with.
Names as ordinary as ``model``, ``parse`` and ``backend`` are only safe inside
a package.

Nothing is imported here, so ``ida_search.py`` keeps deciding for itself when
the modules that need Hex-Rays are pulled in.
"""
