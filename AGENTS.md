s project has an MCP server named `cpp-tools` backed by mcp-cpp.

Use mcp-cpp when semantic C/C++ understanding would be useful.

Use set(CMAKE_EXPORT_COMPILE_COMMANDS ON) in CMakeLists.txt for mcp-cpp.

Prefer it for:

- locating C++ classes, functions, methods, and symbols
- finding callers and references
- inheritance relationships
- finding implementations and overrides
- understanding symbol context
- planning refactors that affect C++ APIs

Typical workflow:

1. Call `get_project_details` when project/build information is needed.
2. Use `search_symbols` to locate the symbol.
3. Use `analyze_symbol_context` for deeper semantic analysis.

Do not use mcp-cpp unnecessarily.

Prefer ripgrep/filesystem tools for:

- arbitrary text
- strings
- comments
- macros when semantic lookup is unsuitable
- CMake/build scripts
- shell scripts
- configuration files

Before modifying a public C++ API, use mcp-cpp to inspect affected
callers, implementations, inheritance, and references.

