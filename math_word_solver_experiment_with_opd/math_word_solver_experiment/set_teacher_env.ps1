$env:TEACHER_BASE_URL = "https://aigw.sotatts.online/v1"
$env:TEACHER_MODEL = "gpt-5.4"
$env:TEACHER_API_KEY_ENV = "AIGW_API_KEY"

if (-not $env:AIGW_API_KEY -and -not $env:TEACHER_API_KEY) {
  Write-Warning "Please set `$env:AIGW_API_KEY before running teacher-based scripts."
}
