#ifndef DREAMTESTS_BRAAMSKARNEY_HPP
#define DREAMTESTS_BRAAMSKARNEY_HPP

#include "UnitTest.hpp"

namespace DREAMTESTS::_DREAM {
    class BraamsKarney : public UnitTest {
    public:
        using UnitTest::UnitTest;
        bool Run(bool) override;
    };
}
#endif
