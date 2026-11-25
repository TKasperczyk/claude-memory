interface ImportMeta {
  readonly dir: string
  readonly path: string
  readonly main?: boolean
}

declare module "bun:test" {
  export type TestFn = () => unknown | Promise<unknown>

  export interface DescribeLike {
    (name: string, fn: () => void): void
    only(name: string, fn: () => void): void
    each<T>(cases: readonly T[]): (name: string, fn: (...args: any[]) => void) => void
  }

  export interface TestLike {
    (name: string, fn: TestFn, timeoutMs?: number): void
    only(name: string, fn: TestFn, timeoutMs?: number): void
    each<T>(cases: readonly T[]): (name: string, fn: (...args: any[]) => unknown, timeoutMs?: number) => void
  }

  export interface Matchers<T = unknown> {
    toBe(expected: unknown): void
    toEqual(expected: unknown): void
    toStrictEqual(expected: unknown): void
    toMatchObject(expected: Record<string, unknown>): void
    toContain(expected: unknown): void
    toHaveLength(expected: number): void
    toBeTruthy(): void
    toBeFalsy(): void
    toBeNull(): void
    toBeUndefined(): void
    toBeDefined(): void
    toBeGreaterThan(expected: number): void
    toBeGreaterThanOrEqual(expected: number): void
    toBeLessThan(expected: number): void
    toBeLessThanOrEqual(expected: number): void
    toBeCloseTo(expected: number, numDigits?: number): void
    toBeInstanceOf(expected: unknown): void
    toMatch(expected: string | RegExp): void
    toThrow(expected?: string | RegExp | Error | (new (...args: any[]) => Error)): void
    readonly not: Matchers<T>
    readonly rejects: Matchers<Promise<unknown>>
    readonly resolves: Matchers<Promise<unknown>>
  }

  export interface ExpectFn {
    <T = unknown>(actual: T): Matchers<T>
    any(ctor: unknown): unknown
    stringContaining(str: string): string
    objectContaining(obj: Record<string, unknown>): Record<string, unknown>
    arrayContaining(arr: unknown[]): unknown[]
  }

  export const describe: DescribeLike
  export const test: TestLike
  export const it: TestLike
  export const expect: ExpectFn
  export function beforeAll(fn: TestFn, timeoutMs?: number): void
  export function afterAll(fn: TestFn, timeoutMs?: number): void
  export function beforeEach(fn: TestFn, timeoutMs?: number): void
  export function afterEach(fn: TestFn, timeoutMs?: number): void
  export function setSystemTime(date?: Date | number): void
}

declare module "bun:sqlite" {
  export interface DatabaseOptions {
    readonly?: boolean
    create?: boolean
    readwrite?: boolean
    strict?: boolean
  }

  export interface Statement<ReturnType = Record<string, unknown>, ParamsType extends unknown[] = unknown[]> {
    all(...params: ParamsType): ReturnType[]
    get(...params: ParamsType): ReturnType | null
    run(...params: ParamsType): { changes: number; lastInsertRowid: number | bigint }
    values(...params: ParamsType): unknown[][]
    finalize(): void
  }

  export class Database {
    constructor(filename?: string, options?: number | DatabaseOptions)
    query<ReturnType = Record<string, unknown>, ParamsType extends unknown[] = unknown[]>(
      sql: string
    ): Statement<ReturnType, ParamsType>
    prepare<ReturnType = Record<string, unknown>, ParamsType extends unknown[] = unknown[]>(
      sql: string
    ): Statement<ReturnType, ParamsType>
    run(sql: string, ...params: unknown[]): { changes: number; lastInsertRowid: number | bigint }
    exec(sql: string): this
    close(throwOnError?: boolean): void
  }
}

declare namespace Bun {
  export interface Server<T = unknown> {
    readonly port: number
    readonly hostname: string
    readonly url: URL
    stop(closeActiveConnections?: boolean): void
  }

  export interface ServeOptions {
    port?: number
    hostname?: string
    unix?: string
    idleTimeout?: number
    fetch(req: Request, server: Server<unknown>): Response | Promise<Response>
    error?(error: Error): Response | Promise<Response>
  }

  export function serve(options: ServeOptions): Server<unknown>

  export interface Subprocess {
    readonly pid: number
    readonly exited: Promise<number>
    readonly exitCode: number | null
    readonly stdout: ReadableStream<Uint8Array> | null
    readonly stderr: ReadableStream<Uint8Array> | null
    kill(signal?: number | NodeJS.Signals): void
  }

  export interface SpawnOptions {
    cwd?: string
    env?: Record<string, string | undefined>
    stdout?: "pipe" | "inherit" | "ignore"
    stderr?: "pipe" | "inherit" | "ignore"
    stdin?: "pipe" | "inherit" | "ignore" | null
  }

  export function spawn(cmd: string[], options?: SpawnOptions): Subprocess

  export function fetch(
    input: string | URL | Request,
    init?: RequestInit & { unix?: string }
  ): Promise<Response>

  export function sleep(ms: number): Promise<void>
}
