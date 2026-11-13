# Security

## Reporting

Report a vulnerability privately: on GitHub, the repository's **Security** tab, then **Report a vulnerability**.
Do not open an issue for it. You will have an answer within a week, and a fix or a plan for one is agreed with
you before anything is said in public.

## What is in scope

cesium serves models over HTTP and a WebSocket, to whoever can reach the port. In scope is anything a client
can do through that API that it should not be able to: read or change another session, take the server down
with a request that is not merely expensive, read files or run code on the machine, get past `--api-key`.
`docs/serving/production.md` says what a server promises.

A checkpoint is code: cesium loads the weights it is pointed at, and a model's own files run with the server's
rights. Serving a checkpoint you do not trust is outside what cesium defends against.

## Versions

The latest release is the one that is fixed.
