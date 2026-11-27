# Security

## Reporting a vulnerability

Report vulnerabilities privately: on GitHub, open the repository's
**Security** tab and choose **Report a vulnerability**. Do not open a
public issue. You will get an answer within a week, and a fix, or a plan
for one, is agreed with you before anything is made public.

## Scope

cesium serves models over HTTP, WebSocket and WebRTC to anyone who can reach the
port. In scope is anything a client can do through that API that it
should not be able to do: read or change another session, take the
server down with a request that is not simply expensive, read files or
run code on the machine, or get past `--api-key`.
`docs/serving/production.md` describes what a server guarantees.

A checkpoint is code: cesium loads the weights it is pointed at, and a
model's own files run with the server's permissions. Serving a checkpoint
you do not trust is outside what cesium defends against.

## Supported versions

Fixes go into the latest release.
