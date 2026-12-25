/// <reference lib="esnext" />

declare module 'bun:sqlite' {
  export type SQLQueryBindings =
    | string
    | number
    | bigint
    | boolean
    | null
    | Uint8Array
    | Record<string, unknown>

  export class Statement<ReturnType = unknown, ParamsType extends SQLQueryBindings[] = SQLQueryBindings[]> {
    all(...params: ParamsType): ReturnType[]
    get(...params: ParamsType): ReturnType | null
    run(...params: ParamsType): { changes: number; lastInsertRowid: number | bigint }
    values(...params: ParamsType): unknown[][]
    finalize(): void
  }

  export class Database {
    constructor(
      filename?: string,
      options?: number | {
        readonly?: boolean
        create?: boolean
        readwrite?: boolean
        strict?: boolean
      }
    )
    run(sql: string, ...params: SQLQueryBindings[]): { changes: number; lastInsertRowid: number | bigint }
    exec(sql: string): this
    query<ReturnType = Record<string, unknown>, ParamsType extends SQLQueryBindings[] = SQLQueryBindings[]>(
      sql: string
    ): Statement<ReturnType, ParamsType>
    prepare<ReturnType = Record<string, unknown>, ParamsType extends SQLQueryBindings[] = SQLQueryBindings[]>(
      sql: string
    ): Statement<ReturnType, ParamsType>
    transaction<Args extends unknown[], Result>(
      fn: (...args: Args) => Result
    ): ((...args: Args) => Result) & {
      deferred: (...args: Args) => Result
      immediate: (...args: Args) => Result
      exclusive: (...args: Args) => Result
    }
    close(throwOnError?: boolean): void
  }
}

declare module 'bun:test' {
  export interface ExpectMatchers<T = unknown> {
    toBe(expected: T): void
    toEqual(expected: unknown): void
    toStrictEqual(expected: unknown): void
    toMatchObject(expected: object): void
    toBeNull(): void
    toBeUndefined(): void
    toBeDefined(): void
    toBeTruthy(): void
    toBeFalsy(): void
    toBeGreaterThan(expected: number): void
    toBeGreaterThanOrEqual(expected: number): void
    toBeLessThan(expected: number): void
    toBeLessThanOrEqual(expected: number): void
    toBeCloseTo(expected: number, numDigits?: number): void
    toContain(expected: unknown): void
    toHaveLength(expected: number): void
    toMatch(expected: RegExp | string): void
    toThrow(expected?: unknown): void
    toBeInstanceOf(expected: unknown): void
    toHaveProperty(key: string | string[], value?: unknown): void
    rejects: ExpectMatchers<Promise<unknown>> & {
      toThrow(expected?: unknown): Promise<void>
    }
    resolves: ExpectMatchers<unknown>
    not: ExpectMatchers<T>
  }

  export function describe(name: string, fn: () => void | Promise<void>): void
  export function it(name: string, fn: () => void | Promise<void>): void
  export function test(name: string, fn: () => void | Promise<void>): void
  export function beforeAll(fn: () => void | Promise<void>): void
  export function afterAll(fn: () => void | Promise<void>): void
  export function beforeEach(fn: () => void | Promise<void>): void
  export function afterEach(fn: () => void | Promise<void>): void
  export function expect<T>(actual: T): ExpectMatchers<T>
  export const mock: {
    <F extends (...args: never[]) => unknown>(fn?: F): F & {
      mock: { calls: Parameters<F>[]; results: Array<{ type: string; value: unknown }> }
      mockClear(): void
      mockReset(): void
    }
  }
}

declare const Bun: {
  sleep(ms: number): Promise<void>
  serve(options: Record<string, unknown>): {
    port: number
    hostname: string
    stop(closeActiveConnections?: boolean): void
  }
}

declare class HTMLRewriter {
  on(selector: string, handler: {
    element?(element: {
      readonly tagName: string
      readonly removed: boolean
      readonly selfClosing: boolean
      getAttribute(name: string): string | null
      remove(): void
      onEndTag(handler: () => void): void
    }): void
  }): this
  onDocument(handler: {
    text?(text: { readonly text: string; readonly lastInTextNode: boolean }): void
  }): this
  transform(response: Response): Response
}
