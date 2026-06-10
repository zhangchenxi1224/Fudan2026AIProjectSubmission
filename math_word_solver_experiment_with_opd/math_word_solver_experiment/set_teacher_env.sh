#!/usr/bin/env bash
export TEACHER_BASE_URL="https://aigw.sotatts.online/v1"
export TEACHER_MODEL="gpt-5.4"
export TEACHER_API_KEY_ENV="AIGW_API_KEY"

if [ -z "${AIGW_API_KEY:-}" ] && [ -z "${TEACHER_API_KEY:-}" ]; then
  printf 'WARNING: please export AIGW_API_KEY before running teacher-based scripts.\n' >&2
fi
