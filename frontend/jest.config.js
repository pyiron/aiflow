module.exports = {
  preset: 'ts-jest',
  testEnvironment: 'jsdom',
  roots: ['<rootDir>/js/__tests__'],
  testMatch: ['**/__tests__/**/*.test.tsx', '**/__tests__/**/*.test.ts'],
  moduleFileExtensions: ['ts', 'tsx', 'js', 'jsx', 'json', 'node'],
  moduleNameMapper: {
    '\\.(css|less|scss|sass)$': 'identity-obj-proxy',
  },
  transform: {
    // The repo has no tsconfig.json — esbuild needs none, so adding one just
    // to build the tests would start feeding the bundler settings too.  ts-jest
    // defaults to jsx:"none" without it, which fails every .tsx suite on
    // "Cannot use JSX unless the '--jsx' flag is provided", so say it here.
    '^.+\\.tsx?$': ['ts-jest', { tsconfig: { jsx: 'react-jsx', esModuleInterop: true } }],
  },
  setupFilesAfterEnv: ['<rootDir>/js/__tests__/setup.ts'],
  collectCoverageFrom: [
    'js/**/*.{ts,tsx}',
    '!js/**/*.test.{ts,tsx}',
    '!js/__tests__/**',
  ],
  coverageDirectory: 'coverage',
  coverageReporters: ['text', 'lcov', 'html'],
};