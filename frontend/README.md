# Motor Health — frontend

Diagnostic workspace generated with [Lovable](https://lovable.dev) (React 19, TanStack Start,
Tailwind 4, bilingual EN / FR), connected to the FastAPI backend of this repository.
See the [main README](../README.md) for the full documentation.

## Run

Start the backend first (see `../backend/README.md`), then:

```powershell
cd frontend
npm ci
npm run dev
```

Open <http://localhost:8080>. In development, every `/api/...` request goes through the Vite proxy
to `http://127.0.0.1:8000` (`vite.config.ts`), so no CORS configuration is needed.

For a deployed frontend, set `VITE_API_BASE_URL` (see `.env.example`) to the backend URL and add
the frontend origin to `CORS_ORIGINS` in `backend/.env`. The API URL can also be changed at runtime
in the gear panel, which also offers an offline **mock mode**.

## Where things are

| File | Role |
|---|---|
| `src/routes/index.tsx` | the diagnostic workspace (form, prediction output, assistant) |
| `src/services/api.ts` | every backend call: URL resolution, timeouts, response validation |
| `src/features/diagnostics/model.ts` | telemetry fields, presets (real held-out readings), offline simulation |
| `src/services/api.test.ts` | API contract and offline-mode tests |

## Scripts

| Command | Purpose |
|---|---|
| `npm run dev` | development server (port 8080) |
| `npm run build` | production build |
| `npm test` | unit tests (Vitest) |
| `npm run lint` | ESLint + Prettier |
