#include <stdio.h>

void* read(void *s){
    char *c = (char*)s;
    printf("%s", c);
    c = "ada";
    return c;
}

read(void("dddd"))