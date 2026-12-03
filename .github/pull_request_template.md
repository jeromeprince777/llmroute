## Linked Issue

Closes #

## Summary of Changes

- 

## Architectural Decisions

- 

## Testing Results

- `uv run ruff check .`: 
- `uv run ruff format --check .`: 
- `uv run pyright`: 
- `uv run pytest --cov=llmroute`: 
- `uv build`: 

## Security Considerations

- [ ] No credentials, tokens, or secrets committed.
- [ ] Raw prompt/response logging remains disabled by default.
- [ ] New inputs/URLs validated against SSRF and size limits.

## Breaking Changes

- None.

## Known Limitations

- 

## Reviewer Checklist

- [ ] Diff is scoped to the linked issue.
- [ ] Tests cover new logic and failure paths without paid API calls.
- [ ] Documentation updated where applicable.
