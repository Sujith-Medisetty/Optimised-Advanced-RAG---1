# Before this goes on a real server

Decided with the owner: the current email + password sign-in is fine for local and trial use. These are for when it is
deployed. Nothing here is built yet. The master list (evaluation plan, VM deployment, known bugs) is `docs/TODO-FUTURE.md`.

## 1. Official sign-in: Google (OpenID Connect), next to passwords
- "Sign in with Google" (authorization-code flow with PKCE; a library such as Authlib). Microsoft can follow the same way.
- Match people by **verified email**. Keep the existing rules: sign-up mode (closed / approval / open), roles, disabled
  accounts, and the admin's approval step still apply to a new Google user.
- Once a person signs in with Google, their password sign-in can be turned off (the provider owns "forgot password" and MFA).
- If enterprise customers need SAML or SCIM, use a broker (Auth0, Keycloak, WorkOS) instead of building it.

## 2. Production standards for the web app
- Serve over HTTPS and turn on `cookie_secure`.
- Server-side session table, so one device can be signed out and an admin can end a person's sessions.
- Optional TOTP two-factor for people who keep a password.
- Audit log: sign-ins, failed sign-ins, password resets, role changes, deletes.
- Real email for invites and "forgot password" (today it only flags the request for an admin).
- Rate limits behind the proxy must see the real client address (trusted proxy headers).

## 3. The MCP server (`src/rag/mcp_server.py`) is a separate door and needs its own auth
- It is not used by the web app (the web agent calls the tools in-process). It is for outside clients such as Claude Desktop or an IDE.
- Needs its own sign-in: OAuth 2.1 for remote clients (the MCP standard), or per-person access tokens that an admin can revoke.
- Every call must run as a real person, with the same file permissions as the web app (their own files plus shared ones).
- Rate limits, audit log entries, and TLS, as above.

## Decided not to do now
- Automatic model routing by question difficulty. Each person keeps one model (plus the optional cheaper model for summaries).
