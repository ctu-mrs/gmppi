#!/bin/bash


for file in *.svg; do
    filepath=$(realpath $file)
    rsvg-convert -f pdf -o $filepath.pdf $filepath
    pdfcrop $filepath.pdf $filepath.pdf
done