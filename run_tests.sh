#!/bin/bash
# Script to run Python and JavaScript tests

echo "============================================"
echo "Running Python Tests (pytest -q)"
echo "============================================"
python -m pytest -q
if [ $? -ne 0 ]; then
    echo "Python tests failed!"
    exit 1
fi
echo ""
echo "Python tests passed!"
echo ""

echo "============================================"
echo "Running JavaScript Tests"
echo "============================================"
cd pyironflow
npm test
if [ $? -ne 0 ]; then
    echo "JavaScript tests failed!"
    cd ..
    exit 1
fi
cd ..
echo ""
echo "JavaScript tests passed!"
echo ""

echo "============================================"
echo "All tests passed successfully!"
echo "============================================"