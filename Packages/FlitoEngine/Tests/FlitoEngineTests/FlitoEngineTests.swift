import Testing
@testable import FlitoEngine

@Test func engineVersionIsSet() {
    #expect(!FlitoEngine.version.isEmpty)
}
