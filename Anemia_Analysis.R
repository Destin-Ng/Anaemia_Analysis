#IMPORTING CLEANED DATA:
library(readxl)
Cleaned_Anemia_Dataset_MATH350 <- read_excel("C:/Users/adria/OneDrive - Bridgewater State University/Regression Analysis/Cleaned Anemia Dataset  MATH350.xlsx")
View(Cleaned_Anemia_Dataset_MATH350)

#Importing Packages
library(car)
library(MASS)

#SETTING UP THE VARIABLE LABELS
names(Cleaned_Anemia_Dataset_MATH350)<-c("X1", "Y", "X2", "X3","X4")


#Since country is a categorical variable it must be recognized as a factor:
Cleaned_Anemia_Dataset_MATH350$X4 <-
  as.factor(Cleaned_Anemia_Dataset_MATH350$X4)

#Centering variables:

Cleaned_Anemia_Dataset_MATH350$X1_centered <-
  scale(Cleaned_Anemia_Dataset_MATH350$X1,
        center = TRUE, scale = FALSE)

Cleaned_Anemia_Dataset_MATH350$X2_centered <-
  scale(Cleaned_Anemia_Dataset_MATH350$X2,
        center = TRUE, scale = FALSE)

Cleaned_Anemia_Dataset_MATH350$X3_centered <-
  scale(Cleaned_Anemia_Dataset_MATH350$X3,
        center = TRUE, scale = FALSE)

#Fitting the Regression Line and function:

anemia_mod<-lm(Y~X1_centered+X2_centered+X3_centered+X4, data=Cleaned_Anemia_Dataset_MATH350)

#Descriptive Statistics:
pairs(Y~X1_centered+X2_centered+X3_centered+X4, data = Cleaned_Anemia_Dataset_MATH350)
summary(anemia_mod)

# Running Diagnostics:

qqnorm(anemia_residuals, main="Normal Probability Plot of Residuals for Anemia Model", xlab="Theoretical Normal Quantiles", ylab="Sample Residuals")
qqline(anemia_residuals)
print("While the Q-Q plot suggests that normal distriubtion can be assumed for the residuals, plotting residuals vs. fitted values is 
      the next step in checking assumptions for our linear model")
anemia_residuals<-anemia_mod$residuals
anemia_fitted<-anemia_mod$fitted.values
plot(anemia_residuals~anemia_fitted, data=Cleaned_Anemia_Dataset_MATH350, main= 
       "Anemia Fitted Values vs. Anemia Resdiuals")
abline(h=0)
#Testing for constant variance through Breusch-Pagan Test:
print("Ho: Constant Error Variance")
print("Ha:Nonconstant Error Variance") 
ncvTest(anemia_mod)

print("With a p-value of .0002 below the alpha level of 95%(0.05) there is evidence of heteroedasticity
      Therefore, the model does not seem to fit the data adequately")

#Transforming the Y:
print("With the checks and BP test suggesting a lack of fit, appropriate action may be to transform Y. 
      Thus, Box-Cox transfromation will be employed")
summary(powerTransform(anemia_mod))

print("This lamba can be visually verfied by using boxcox=")
boxCox(anemia_mod, data=Cleaned_Anemia_Dataset_MATH350)

print("As can be seen, the lamba previously found of 1.0468 to best to transform Y. However, this is really close to 1 (transformation=none) therefore 
a new model seems to be the better option.")

#Testing for Multicolinearity
vif(anemia_mod)
print("After checking for Variance Inflation Factor (VIF), it can be seen that the orignal model exhibits severe multicollinearity.")
print( "Any VIF or GVIF (generalized VIF) > 10 is severly problematic!")

cor(Cleaned_Anemia_Dataset_MATH350[c("X1_centered", "X2_centered", "X3_centered")])
print("It can be seen that the centered variables of X2 and X3 are highly correlated. The next step would be to find a reduced model that alleviates the issue")

anemia_mod2<-lm(Y~X1_centered+X3_centered+X4, data=Cleaned_Anemia_Dataset_MATH350)
pairs(Y~X1_centered+X3_centered+X4, data=Cleaned_Anemia_Dataset_MATH350)
summary(anemia_mod2)

anemia_mod3<-lm(Y~X1_centered+X2_centered+X4, data=Cleaned_Anemia_Dataset_MATH350)
pairs(Y~X1_centered+X2_centered+X4, data=Cleaned_Anemia_Dataset_MATH350)
summary(anemia_mod3)
print("These are the VIFs after reducing the model by eliminating X2_centered and X3_centered in their respective reduced models:")
vif(anemia_mod2)
vif(anemia_mod3)

print("It can be seen that after removing X2_centered (PREVALENCE OF ANEMIA IN PREGANT WOMEN), the GVIF of X3_centered(PREVALENCE OF ANEMIA IN WOMEN OF REPRODUCTIVE AGE) drops to 14.508 compared to 29.260 in the orignal model")
print("While either model significantly reduces GVIF, in neither model is multicolinearity completely resolved.")

# General Linear Test: Comparing 3 models, full model and reduced model
print("Comparing the three models'variance, we get:")
anova(anemia_mod2, anemia_mod)
anova(anemia_mod3, anemia_mod)

print("It has been determined that X2 & X3, both of which are centered, are highly correlated; also removing either variance produces a statisiticall significant reduction in explanatory power.")
print("By examining each models' adjustd R squared an informed decision could be made about which reduced model is more appropriate.")
summary(anemia_mod2)$adj.r.squared
summary(anemia_mod3)$adj.r.squared

print("Both reduced models' adjusted R-Squared are very strong; practically X2 and X3 overlap with pregnant women being a natural subset of the set of all women of reproductive age.Therefore I will continue with amemia_mod2.")

#Testing the interaction between X3 and Country
# Investigating X3's relationship with Country

country_X3 <- lm(X3_centered ~ X4,
                 data = Cleaned_Anemia_Dataset_MATH350)
summary(country_X3)
summary(country_X3)$adj.r.squared


#testing interaction across all countries
anemia_across_countries<- lm(Y~X1_centered+ X3_centered*X4, data=Cleaned_Anemia_Dataset_MATH350)

print("Ho:The relationship between women's anemia prevalence and childhood anemia prevalence does not differ across countries.")
print("Ha:At least one country's relationship differs from the reference country's relationship.")
summary(anemia_across_countries)
anova(anemia_mod2, anemia_across_countries)

print("It can be seen by the partial F-test, that the p-value of <2.2e-16 indicates that there is strong evidence against a uniform relationship between women's anemia prevalence anf childhood anemia prevalence across the obsevered countries.")

# Testing whether temporal trends differ by country

anemia_year_interaction <- lm(
  Y ~ X1_centered*X4 + X3_centered*X4,
  data = Cleaned_Anemia_Dataset_MATH350
)

# Comparing models
anova(anemia_across_countries,
      anemia_year_interaction)

#comparing adjusted r-squared:
summary(anemia_year_interaction)$adj.r.squared
summary(anemia_across_countries)$adj.r.squared
print("The adjusted R-squared for the country-specfic year interactio model yields a slightly higher adjusted R_squared of 0.9999648")

#final multicollinearity assessment

vif(anemia_year_interaction, type = "predictor")
    
#Running diagnostics:
qqnorm(anemia_year_interaction$residuals, main="Normal Probability Plot of Residuals for Anemia Model", xlab="Theoretical Normal Quantiles", ylab="Sample Residuals")
qqline(anemia_year_interaction$residuals)

plot(anemia_year_interaction$residuals~anemia_year_interaction$fitted, data=Cleaned_Anemia_Dataset_MATH350, main= 
       "Anemia Fitted Values vs. Anemia Resdiuals")
abline(h=0)
#Testing for constant variance through Breusch-Pagan Test:
print("Ho: Constant Error Variance")
print("Ha:Nonconstant Error Variance") 
ncvTest(anemia_year_interaction)
print("While the VIFs for the predictors of the latest model are acceptable, the Anemia V Residual Plot shows that a clustering effect and funneling effect is present so applying Box-Cox should work.")

summary(powerTransform(anemia_year_interaction))

print("This lamba can be visually verfied by using boxcox=")
boxCox(anemia_year_interaction, data=Cleaned_Anemia_Dataset_MATH350)

print("As can be seen, the lamba previously found of 0.8218 to best to transform Y. However, this is really close to 1 (transformation=none) therefore 
this original model seems to be the best option.")

print("What could be applied is WLS (Weighted Least Squares); WLS assigns a weight to each observation so that data points with different variance have proportinal influence on the fitted line")

sd_model<-lm(abs(resid(anemia_year_interaction))~anemia_year_interaction$fitted.values)

weights_est<-1/(fitted(sd_model)^2)
model_wls<-lm(Y~X1_centered*X4+X3_centered*X4, data=Cleaned_Anemia_Dataset_MATH350, weights = weights_est)
summary(model_wls)

# Weighted residuals: sqrt(w_i) * (y_i - y_hat_i)
weighted_res <- resid(model_wls) * sqrt(weights(model_wls))

plot(fitted(model_wls), weighted_res,
     xlab = "Fitted Values",
     ylab = "Weighted Residuals")
abline(h = 0, lty = 2)
 
