
#ifndef VAR_H
#define VAR_H

class var
{

public:
   char name[20];
   int sgfn; // storage grid function number
   float SoA[3];
   float propspeed;

public:
   var(const char *namei, int sgfni,
       const float SYM1, const float SYM2, const float SYM3);
   // original interface:
   // var(char *namei, int sgfni,
   //     const float SYM1, const float SYM2, const float SYM3);

   ~var();

   void setpropspeed(const float vl);
};

#endif /* VAR_H */
